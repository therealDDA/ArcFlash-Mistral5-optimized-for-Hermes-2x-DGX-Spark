"""The smaller parts: engine folders, memory plan, stall rule, weights fingerprint, smoke client, fleet doctor, memory guard, build script."""
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "lib"))
sys.path.insert(0, HERE)
import af_config  # noqa: E402
import af_dist  # noqa: E402
import af_mem  # noqa: E402
import af_smoke  # noqa: E402
import af_sock  # noqa: E402
import af_weights  # noqa: E402
import op_ring  # noqa: E402
from lab import KNOBS, WORKER, make_dist, write  # noqa: E402

LINUX = sys.platform == "linux"


def elf(needed, machine=183, glibc="GLIBC_2.38"):
    """A minimal ELF file with a dynamic section and one version requirement."""
    names = b"\0" + b"".join(n.encode() + b"\0" for n in (*needed, glibc))
    off = lambda n: names.index(b"\0" + n.encode() + b"\0") + 1
    dyn = b"".join(struct.pack("<qQ", 1, off(n)) for n in needed) + struct.pack("<qQ", 0, 0)
    ver = struct.pack("<HHIII", 1, 1, off(needed[0]), 16, 0) + struct.pack("<IHHII", 0, 0, 2, off(glibc), 0)
    pos, body, secs = 64, b"", [(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    for kind, data, link, info in ((3, names, 0, 0), (6, dyn, 1, 0), (0x6FFFFFFE, ver, 1, 1)):
        secs.append((0, kind, 0, 0, pos + len(body), len(data), link, info, 0, 0))
        body += data
    head = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 2, machine, 1, 0, 0, pos + len(body), 0, 64, 0, 0, 64, len(secs), 1)
    return head + body + b"".join(struct.pack("<IIQQQQIIQQ", *s) for s in secs)


GOOD = ("libcublasLt.so.13", "libcublas.so.13", "libibverbs.so.1", "libc.so.6")


class Dist(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="af-dist-")
        self.addCleanup(shutil.rmtree, self.d, True)
        self.src, self.build, self.dist = (os.path.join(self.d, x) for x in ("tree", "build", "dist"))
        write(f"{self.src}/src/engine.cu", 'getenv("NC_ONE"); getenv("NC_TWO");\n')
        write(f"{self.src}/include/af_knobs.def", KNOBS)
        write(f"{self.src}/Makefile", "all:\n")
        self.engine(elf(GOOD))

    def engine(self, data):
        os.makedirs(self.build, exist_ok=True)
        time.sleep(0.02)
        for n, b in (("nemochonk_engine", data), ("libnc_shm.so", b"so")):
            with open(f"{self.build}/{n}", "wb") as f:
                f.write(b)

    def pack(self):
        return af_dist.pack(self.src, self.build, self.dist, toolkit="13.3.73")

    def test_pack_verify_pick(self):
        out = self.pack()
        man = af_dist.verify(out)
        self.assertEqual(os.path.basename(out), man["engine_sha256"][:12])
        self.assertEqual((man["glibc_max"], man["toolkit"], man["needed"]), ("2.38", "13.3.73", list(GOOD)))
        with open(f"{out}/env_names.txt") as f:
            self.assertEqual(f.read().split(), ["NC_ONE", "NC_TWO"])
        self.assertEqual(af_dist.pick(self.src, [self.dist], ""), (out, []))
        if LINUX:
            self.assertEqual(subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=out).returncode, 0)
        write(f"{self.src}/src/engine.cu", "int x;\n")
        got, warn = af_dist.pick(self.src, [self.dist], "")
        self.assertEqual(got, out)
        self.assertIn("no build of the current engine sources", warn[0])
        with open(f"{out}/libnc_shm.so", "ab") as f:
            f.write(b"!")
        self.assertRaisesRegex(af_dist.DistError, "libnc_shm.so does not match", af_dist.verify, out)

    def test_refusals(self):
        for data, why in ((elf(GOOD[:2] + GOOD[3:]), "does not link libibverbs.so.1"), (elf(GOOD, machine=62), "not an arm64"),
                          (b"#!/bin/sh", "not a 64-bit little endian ELF")):
            self.engine(data)
            self.assertRaisesRegex(af_dist.DistError, why, self.pack)
        self.engine(elf(GOOD))
        write(f"{self.src}/src/k.cu", 'asm("cp.async.bulk.shared.global [%0], [%1], 64;");\n')
        os.utime(f"{self.src}/src/k.cu", (1, 1))
        self.assertRaisesRegex(af_dist.DistError, "cp.async.bulk is not allowed", self.pack)
        write(f"{self.src}/src/k.cu", "// cp.async.bulk is slow here\n")
        os.utime(f"{self.src}/src/k.cu", (1, 1))
        self.pack()
        future = time.time() + 60
        os.utime(f"{self.src}/src/k.cu", (future, future))
        self.assertRaisesRegex(af_dist.DistError, "newer than the engine", self.pack)

    def test_upstream_tree_without_registry(self):
        os.unlink(f"{self.src}/include/af_knobs.def")
        self.assertEqual(af_config.load_registry(self.pack() + "/af_knobs.def"), {})

    def test_prune_keeps_the_newest(self):
        made = [make_dist(self.dist, b"e%d" % i, built=f"2026-01-0{i}T00:00:00Z") for i in range(1, 6)]
        write(f"{self.dist}/notes.txt", "mine")
        write(f"{made[1]}/extra.txt", "mine")
        gone = af_dist.prune(self.dist, 2, [os.path.basename(made[0])])
        self.assertEqual(gone, [os.path.basename(made[2])])
        self.assertTrue(os.path.exists(f"{made[0]}/nemochonk_engine"), "spared")
        self.assertTrue(os.path.exists(f"{made[1]}/extra.txt"), "a folder with other files is left in place")
        self.assertTrue(os.path.exists(f"{self.dist}/notes.txt"))


class Memory(unittest.TestCase):
    def plan(self, **kv):
        reg = af_config.parse_registry(KNOBS)
        p = af_config.resolve(kv, {}, {"AF_WORKER": WORKER, "AF_MODEL_DIR": "/m"}, reg, os.path.join(ROOT, "presets"), home="/h", root="/r")
        self.assertEqual(p["errors"], [])
        return p

    def test_builtin(self):
        turbo = af_mem.builtin(self.plan(), True)
        up = af_mem.builtin(self.plan(AF_PROFILE="upstream"), True)
        diff = [(turbo["ranks"][r]["need"] - up["ranks"][r]["need"]) / af_mem.GIB for r in (0, 1)]
        self.assertEqual([round(x, 2) for x in diff], [4.28, 4.28])          # 3.95 for the pool and slots, 0.33 for the split buffers
        self.assertGreater(turbo["ranks"][1]["need"], turbo["ranks"][0]["need"], "rank 1 holds the vision tower")
        self.assertEqual(af_mem.judge(turbo, [119, 119], 2.0), ([], []))
        bad, warn = af_mem.judge(turbo, [119, 116], 2.0)
        self.assertEqual(bad, [], "the residual is an estimate, so a small gap is a warning")
        self.assertIn("rank 1 needs", warn[0])
        self.assertIn("rank 1 needs", af_mem.judge(turbo, [119, 116], 2.0, 0)[0][0])
        self.assertIn("rank 1 needs", af_mem.judge(turbo, [119, 110], 2.0)[0][0])
        self.assertEqual(af_mem.judge(turbo, [0, 0], 2.0), ([], []), "unknown free memory is not a refusal")

    def test_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            mem, path = af_mem.builtin(self.plan(), True), f"{d}/c.json"
            counted = [x["counted"] / af_mem.GIB for x in mem["ranks"]]
            facts = {"rank0": {"bet1a_gib": 0.5, "pca_u8_gib": 0.6875}, "rank1": {"optc_gib": 0.25}}
            now = [118 - counted[0] - 0.5 - 0.6875 - 2.0, 118 - counted[1] - 0.25 - 3.0]
            self.assertIsNone(af_mem.read_calib(path, "k"))
            self.assertEqual(af_mem.save_calib(path, "k", mem, facts, [118, 118], now), [2.0, 3.0])
            self.assertEqual([round(x, 2) for x in af_mem.read_calib(path, "k")], [2.3, 3.3])
            self.assertIsNone(af_mem.read_calib(path, "other engine"))
            again = af_mem.builtin(self.plan(), True, af_mem.read_calib(path, "k"))
            self.assertEqual(again["ranks"][0]["counted"], mem["ranks"][0]["counted"])
            self.assertLess(again["ranks"][0]["need"], mem["ranks"][0]["need"])
            with self.assertRaises(ValueError):
                af_mem.save_calib(path, "k", mem, facts, [118, 118], [118, 118])
            self.assertEqual([round(x, 2) for x in af_mem.read_calib(path, "k")], [2.3, 3.3], "the old value stays")

    def test_memplan_hook(self):
        with tempfile.TemporaryDirectory() as d:
            tool = f"{d}/memplan.py"
            row = '{"rows": {"weights": 91268055040}, "items": {"weights": 5, "residual": 7, "shadow_u8": 9}, "transient": 3221225472, "need": 107374182400}'
            write(tool, "import sys\nopen(sys.argv[0] + '.args', 'w').write(' '.join(sys.argv[1:]))\n"
                  f"print('''{{\"ranks\": [{row}, {row}], \"errors\": [\"rank 1: too much\"]}}''')\nsys.exit(3)\n")
            res, why = af_mem.from_memplan(tool, self.plan(), d, [118.0, 117.0])
            self.assertEqual(why, "")
            self.assertEqual((res["source"], res["ranks"][0]["need"], res["ranks"][0]["counted"]), ("memplan", 100 << 30, 5))
            self.assertEqual(af_mem.judge(res, [118, 117], 2.0), ([], ["rank 1: too much"]), "below the reserve only costs optional shadows")
            self.assertEqual(len(af_mem.judge(res, [118, 117], 4.0, 0)[0]), 2, "3 GiB left with the shadows, 4 wanted")
            with open(tool + ".args") as f:
                args = f.read()
            for want in ("--idle-gib 118.00,117.00", "AF_POOL_TOKENS=4194304", "AF_KV_SPLIT=2", "AF_SLOTS=8", "AF_CHUNK=16384", "PLAN_PCA=1"):
                self.assertIn(want, args)
            write(tool, "import sys\nsys.exit('memplan: boom')\n")
            self.assertEqual(af_mem.from_memplan(tool, self.plan(), d, [0, 0]), (None, "memplan: boom"))
            self.assertEqual(af_mem.from_memplan(f"{d}/none.py", self.plan(), d, [0, 0]), (None, ""))
            write(tool, "print('[]')\n")
            self.assertIn("output not understood", af_mem.from_memplan(tool, self.plan(), d, [0, 0])[1])
            write(tool, "import sys\nif '--model-dir' in sys.argv: sys.exit('memplan: bad header')\n"
                  f"print('''{{\"ranks\": [{row}, {row}], \"errors\": []}}''')\n")
            res, why = af_mem.from_memplan(tool, self.plan(), d, [0, 0])
            self.assertEqual((res["source"], why), ("memplan", ""))
            self.assertIn("could not be read (memplan: bad header)", res["notes"][0])
            write(tool, "print('{\"ranks\": [], \"errors\": [\"bad setting\"]}')\nimport sys\nsys.exit(3)\n")
            res, _ = af_mem.from_memplan(tool, self.plan(), d, [0, 0])
            self.assertEqual(af_mem.judge(res, [0, 0], 2.0), (["bad setting"], []), "a setting that cannot work is refused without the free memory")

    def test_presets_in_the_real_planner(self):
        """Skipped until tools/memplan.py is merged. 118.9 GiB is its value for an idle DGX Spark."""
        tree = os.environ.get("ARCFLASH_TREE") or os.path.dirname(ROOT)
        tool, reg = f"{tree}/tools/memplan.py", af_config.load_registry(f"{tree}/include/af_knobs.def")
        if not os.path.isfile(tool):
            self.skipTest("no tools/memplan.py")
        for name in af_config.preset_names(os.path.join(ROOT, "presets")):
            with self.subTest(name):
                p = af_config.resolve({"AF_PROFILE": name}, {}, {"AF_WORKER": WORKER, "AF_MODEL_DIR": "/none"}, reg, os.path.join(ROOT, "presets"))
                if any("needs AF_KV_SPLIT" in e for e in p["errors"]):
                    continue
                res, why = af_mem.from_memplan(tool, p, "/none", [118.9, 118.9])
                self.assertEqual(why, "")
                self.assertEqual((res["source"], res["errors"]), ("memplan", []))


class Stall(unittest.TestCase):
    def feed(self, seq, stall=60, legacy=900):
        s = af_sock.Stall(stall, legacy)
        for t, h in seq:
            if why := s.poll(h, t):
                return t, why
        return None

    def test_progress_reports(self):
        busy = lambda ms: {"active_sessions": 1, "af_idle_ms": ms}
        self.assertIsNone(self.feed([(0, busy(100)), (10, busy(6000)), (20, busy(59000)), (30, busy(10))]))
        self.assertIsNone(self.feed([(0, {"active_sessions": 0, "af_idle_ms": 9e6}), (10, {"active_sessions": 0, "af_idle_ms": 9e6})]), "idle is fine")
        self.assertEqual(self.feed([(0, busy(61000)), (10, busy(71000))])[0], 10, "two polls in a row")
        self.assertIsNone(self.feed([(0, busy(61000)), (10, busy(5)), (20, busy(61000))]))

    def test_counters_only(self):
        h = lambda n, a=1: {"active_sessions": a, "generation_tokens_total": n, "uptime_s": n}
        self.assertIsNone(self.feed([(t, h(5)) for t in range(0, 900, 10)]))
        t, why = self.feed([(t, {"active_sessions": 1, "generation_tokens_total": 5, "uptime_s": t}) for t in range(0, 2000, 10)])
        self.assertEqual(t, 910)
        self.assertIn("no counter moved", why)
        self.assertIsNone(self.feed([(t, h(t // 500)) for t in range(0, 3000, 10)]))

    def test_no_answer(self):
        self.assertIsNone(self.feed([(0, None), (100, None), (110, {"active_sessions": 0}), (120, None), (230, None)]))
        self.assertIn("no health answer", self.feed([(0, None), (130, None)])[1])


class Commands(unittest.TestCase):
    """The command line of af_sock.py against a socket that answers from a list."""
    def serve(self, replies):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        s = socket.socket(socket.AF_UNIX)
        s.bind(f"{d.name}/s")
        s.listen(4)
        self.addCleanup(s.close)
        got = []

        def loop():
            for r in replies:
                c, _ = s.accept()
                with c:
                    got.append(json.loads(c.recv(65536)))
                    c.sendall(json.dumps(r).encode() + b"\n")
        threading.Thread(target=loop, daemon=True).start()
        return f"{d.name}/s", got

    def drain(self, replies, limit="1"):
        path, got = self.serve(replies)
        rc = subprocess.run([sys.executable, af_sock.__file__, "drain", path, "--max", limit, "--period", "0.05"], capture_output=True, text=True, timeout=30).returncode
        return rc, got

    def test_drain(self):
        new = {"active_sessions": 1, "af_admin": 1}
        rc, got = self.drain([new, {"ok": True, "idle": True, "refusing": True}], "30")
        self.assertEqual((rc, got), (0, [{"health": True}, {"af": "drain", "seconds": 30.0}]))
        self.assertEqual(self.drain([new, {"ok": True, "idle": False}])[0], 1)
        rc, got = self.drain([{"active_sessions": 1}, {"active_sessions": 1}, {"active_sessions": 0}])
        self.assertEqual((rc, got), (0, [{"health": True}] * 3), "an engine without commands never sees one: it would generate text from it")

    def test_admin(self):
        path, got = self.serve([{"status": "ok"}])
        self.assertIsNone(af_sock.admin(path, "knobs"))
        self.assertEqual(len(got), 1)
        self.assertIsNone(af_sock.admin("/nonexistent/s", "knobs"))
        path, got = self.serve([{"af_admin": 1}, {"ok": True, "epoch": 1}])
        self.assertEqual(af_sock.admin(path, "knobs", set={"AF_X": 1}), {"ok": True, "epoch": 1})
        self.assertEqual(got[1], {"af": "knobs", "set": {"AF_X": 1}})


class Ring(unittest.TestCase):
    NAMES = {8: "FORWARD_TRUNK_RANGE", 1: "RESET_SLOT"}

    @staticmethod
    def ring(rank, recs, now=100.0):
        out = f"[af-ring] rank {rank} begin, {len(recs)} records, now {int(now * 1e9)}\n"
        for r in recs:
            out += f"[af-ring] {r[0]} {int(r[1] * 1e9)} op={r[2]} " + ("end\n" if len(r) == 3 else f"a={r[3]} b={r[4]} c=0\n")
        return "engine line\n" + out + f"[af-ring] rank {rank} end\n"

    def judge(self, zero, one, **kw):
        return op_ring.judge(self.ring(0, zero, **kw), self.ring(1, one, **kw), self.NAMES)

    def test_verdicts(self):
        zero = [(1, 90, 1, 0, 0), (2, 91, 8, 0, 16384), (3, 92, 8, 0, 100)]
        self.assertIn("rank 1 is inside command 2 FORWARD_TRUNK_RANGE (a=0 b=16384 c=0) since 9.0 s, rank 0 has sent 1 more",
                      self.judge(zero, [(1, 90, 1, 0, 0), (1, 90.5, 1), (2, 91, 8, 0, 16384)])[0])
        self.assertIn("rank 1 finished command 2 and waits, but rank 0 has sent 1 more", self.judge(zero, [(2, 91, 8, 0, 16384), (2, 91.5, 8)])[0])
        both = [(1, 90, 1, 0, 0), (1, 90.5, 1), (2, 91, 8, 0, 16384), (2, 91.5, 8), (3, 92, 8, 0, 100), (3, 93, 8)]
        self.assertIn("in step: both finished command 3", self.judge(zero, both)[0])
        self.assertIn("part at command 3: rank 0 sent FORWARD_TRUNK_RANGE (a=0 b=100 c=0), rank 1 got op 77", self.judge(zero, both[:4] + [(3, 92, 77, 0, 100)])[0])
        self.assertIn("rank 0 was read first", self.judge(zero[:2], both)[0])
        self.assertIn("done in 1000.0 ms", "\n".join(self.judge(zero, both)))

    def test_missing_and_cut_lists(self):
        good = self.ring(0, [(1, 90, 1, 0, 0)])
        self.assertIn("no command ring in the log of rank 1", op_ring.judge(good, "nothing", {})[0])
        self.assertIn("rank 0 and 1", op_ring.judge("", "", {})[0])
        cut = good + "[af-ring] rank 0 begin, 9 records, now 5\n[af-ring] 7 5 op=1 a=0 b=0 c=0\n"
        self.assertEqual(sorted(op_ring.last_ring(cut).start), [1], "the last complete list counts")
        self.assertIn("no commands yet", op_ring.judge(self.ring(0, []), self.ring(1, []), {})[0])

    def test_names(self):
        n = op_ring.op_names(REPO)
        self.assertEqual((n[8], n[99], n[80]), ("FORWARD_TRUNK_RANGE", "SHUTDOWN", "AF_OP_KNOBS"))


class Weights(unittest.TestCase):
    def test_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("params.json", "tekken.json"):
                write(f"{d}/{n}", "{}")
            write(f"{d}/consolidated.safetensors.index.json", json.dumps({"weight_map": {"a": "s1", "b": "s2", "c": "s1"}}))
            write(f"{d}/s1", "x" * 10)
            f = af_weights.fingerprint(d)
            self.assertEqual((f["complete"], f["shards"], f["missing"]), (0, 2, 1))
            write(f"{d}/s2", "y" * 20)
            f = af_weights.fingerprint(d, "best.bin,nc_pca256.bin")
            self.assertEqual((f["complete"], f["bytes"], f["sidecar"]), (1, 30, "none"))
            write(f"{d}/nc_pca256.bin", "p")
            g = af_weights.fingerprint(d, "best.bin,nc_pca256.bin")
            self.assertEqual((g["sidecar"], g["digest"]), ("nc_pca256.bin", f["digest"]))
            write(f"{d}/s2", "y" * 21)
            self.assertNotEqual(af_weights.fingerprint(d)["digest"], f["digest"])
        self.assertEqual(af_weights.fingerprint("/nonexistent")["complete"], 0)


class SmokeClient(unittest.TestCase):
    def test_image_and_prompt(self):
        png = af_smoke.red_png()
        try:
            from PIL import Image
            import io
            im = Image.open(io.BytesIO(png)).convert("RGB")
            self.assertEqual((im.size, im.getpixel((5, 60))), ((64, 64), (255, 0, 0)))
        except ImportError:
            self.assertEqual(png[:4], b"\x89PNG")
        p = af_smoke.long_prompt("s")
        self.assertEqual(p.count(af_smoke.WORD), 1)
        self.assertGreater(len(p), 14000)
        self.assertNotEqual(p.splitlines()[0], af_smoke.long_prompt("t").splitlines()[0])


class Doctor(unittest.TestCase):
    FACTS = """0 want_engine=E
{0}0 link a h 192.0.2.1/24 3 9000 200000 up
{1}1 link a h 192.0.2.2/24 3 9000 200000 up
"""
    NODE = ("home=/h", "docker=29", "runtime=nvidia", "driver=580", "kernel=6.17", "verbs=4", "disk_kb=99999999", "time=1000", "engine=E",
            "throttle=0x0000000000000001", "weights_complete=1", "weights_shards=5", "weights_digest=d", "image=sha256:aa", "layers=l")

    def run_doctor(self, change=lambda t: t):
        text = self.FACTS.format(*("".join(f"{r} {x}\n" for x in self.NODE) for r in (0, 1)))
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write(change(text))
            f.flush()
            p = subprocess.run([sys.executable, os.path.join(ROOT, "fleet-doctor.py"), "--facts", f.name], stdout=subprocess.PIPE, text=True)
        return p.returncode, p.stdout

    def test_table_and_findings(self):
        rc, out = self.run_doctor()
        self.assertEqual(rc, 0, out)
        self.assertIn("nothing to fix", out)
        for a, b, code, want in (("1 driver=580", "1 driver=590", 1, "NVIDIA drivers differ"), ("1 weights_digest=d", "1 weights_digest=x", 1, "checkpoints"),
                                 ("1 docker=29", "1 docker=no", 1, "Docker does not answer"), ("1 time=1000", "1 time=1090", 0, "clocks differ by 90 s"),
                                 ("1 link a h 192.0.2.2/24 3 9000", "1 link a h 192.0.2.2/24 3 1500", 0, "MTU 1500"),
                                 ("0 want_engine=E", "0 want_engine=", 1, "no engine build"), ("1 verbs=4", "1 foreign=other\n1 verbs=4", 1, "GPU container other"),
                                 ("0 throttle=0x0000000000000001", "0 throttle=0x0000000000000044", 0, "throttled")):
            rc, out = self.run_doctor(lambda t: t.replace(a, b))
            self.assertEqual(rc, code, out)
            self.assertIn(want, out)
        self.assertEqual(self.run_doctor(lambda t: "0 error=ssh refused\n")[0], 1)


@unittest.skipUnless(LINUX and shutil.which("setsid"), "runs in the dev container")
class Guard(unittest.TestCase):
    """memguard.sh with a synthetic /proc/meminfo and a fake docker that records the kill."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="af-guard-")
        self.addCleanup(shutil.rmtree, self.d, True)
        write(f"{self.d}/bin/docker", f"#!/bin/bash\necho \"$*\" >> {self.d}/kills\n")
        os.chmod(f"{self.d}/bin/docker", 0o755)
        self.free(20)

    def free(self, gib):
        write(f"{self.d}/new", f"MemTotal: 127500000 kB\nMemAvailable: {int(gib * 1048576)} kB\n")
        os.replace(f"{self.d}/new", f"{self.d}/meminfo")

    def guard(self, *args):
        env = {"PATH": f"{self.d}/bin:{os.environ['PATH']}", "ARCFLASH_MEMINFO": f"{self.d}/meminfo", "TMPDIR": self.d}
        return subprocess.run(["bash", os.path.join(ROOT, "memguard.sh"), *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def read(self, name):
        if not os.path.exists(f"{self.d}/{name}"):
            return ""
        with open(f"{self.d}/{name}") as f:
            return f.read()

    def kills(self):
        return self.read("kills").splitlines()

    def test_floors(self):
        p = self.guard("start", "arcflash-m5", "2", f"{self.d}/log", f"{self.d}/pid", "1.5", "1", f"{self.d}/samples")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.addCleanup(self.guard, "stop", f"{self.d}/pid")
        self.free(1.5)
        time.sleep(0.8)
        self.free(20)
        time.sleep(0.8)
        self.assertEqual(self.kills(), [], "a short dip is not a reason to kill")
        self.free(1.5)
        time.sleep(3)
        self.assertEqual(self.kills()[:1], ["kill arcflash-m5"])
        self.assertIn("recovered: no kill", self.read("log"))
        self.assertIn("trigger=sustained", self.read("log"))
        with open(f"{self.d}/samples") as f:
            t, kb = f.readline().split()
        self.assertIn(int(kb), (20 * 1048576, int(1.5 * 1048576)))
        self.assertLess(abs(int(t) / 1000 - time.time()), 60)
        self.guard("stop", f"{self.d}/pid")
        self.assertFalse(os.path.exists(f"{self.d}/pid"))
        n = len(self.kills())
        self.guard("start", "arcflash-m5", "2", f"{self.d}/log", f"{self.d}/pid", "60", "1")
        self.free(0.5)
        time.sleep(2)
        self.assertGreater(len(self.kills()), n, "under the hard floor it does not wait")


class Build(unittest.TestCase):
    def test_print_image(self):
        out = subprocess.run(["/bin/bash", os.path.join(ROOT, "build.sh"), "--print-image"], stdout=subprocess.PIPE, text=True, check=True).stdout
        with open(os.path.join(ROOT, "docker/Dockerfile.runtime"), "rb") as f:
            self.assertEqual(out.strip(), "arcflash-m5-runtime:" + hashlib.sha256(f.read()).hexdigest()[:12])

    def test_base_images_are_pinned(self):
        for n, tag in (("runtime", "13.3.1-runtime"), ("build", "13.3.1-devel")):
            with open(os.path.join(ROOT, f"docker/Dockerfile.{n}")) as f:
                self.assertRegex(f.read(), rf"ARG BASE=nvidia/cuda:{tag}-ubuntu24.04@sha256:[0-9a-f]{{64}}\n")

    def test_ship_refuses_and_dry_runs(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(ROOT, f"{d}/arcflash", ignore=shutil.ignore_patterns("state", "archive", "dist", "tests", "__pycache__"))
            made = make_dist(f"{d}/arcflash/dist")
            write(f"{d}/Makefile", "all:\n")
            write(f"{d}/bin/ssh", f"#!/bin/bash\necho called >> {d}/ssh\n")
            write(f"{d}/bin/rsync", f"#!/bin/bash\necho called >> {d}/ssh\n")
            write(f"{d}/bin/nvidia-smi", "#!/bin/bash\nexit 1\n")
            for n in ("ssh", "rsync", "nvidia-smi"):
                os.chmod(f"{d}/bin/{n}", 0o755)
            env = {"PATH": f"{d}/bin:{os.environ['PATH']}", "HOME": d}
            run = lambda *a, **e: subprocess.run(["/bin/bash", f"{d}/arcflash/ship.sh", *a], env={**env, **e}, stdout=subprocess.PIPE,
                                                 stderr=subprocess.STDOUT, text=True)
            p = run(WORKER)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("nothing is contacted", p.stdout)
            p = run("--dry-run", WORKER, "spark-b")
            self.assertEqual(p.returncode, 0, p.stdout)
            self.assertIn(os.path.basename(made), p.stdout)
            self.assertFalse(os.path.exists(f"{d}/ssh"))
            self.assertNotEqual(run("--dry-run", "a;b").returncode, 0)
            self.assertEqual(run(WORKER, AF_ALLOW_REMOTE="1").returncode, 0)
            self.assertTrue(os.path.exists(f"{d}/ssh"))


if __name__ == "__main__":
    unittest.main()
