"""The knob registry as the launcher and the engine see it, and the hooks that use it. ARCFLASH_TREE=<other tree> checks that tree."""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
import af_config as C  # noqa: E402

TREE = os.environ.get("ARCFLASH_TREE") or os.path.dirname(os.path.dirname(HERE))
DEF = os.path.join(TREE, "include/af_knobs.def")
PRESETS = os.path.join(os.path.dirname(HERE), "presets")
PRINTER = r"""
#include "af_knobs.h"
#include <cstdio>
int main() {
    using namespace nc;
    for (int i = 0; i < static_cast<int>(AfKnob::COUNT_); ++i) {
        const auto& k = af_info(static_cast<AfKnob>(i));
        std::printf("%s|%d|%d|%lld|%lld|%lld|%lld\n", k.name, static_cast<int>(k.klass), static_cast<int>(k.numerics), (long long)k.off,
                    (long long)k.def, (long long)k.lo, (long long)k.hi);
    }
    for (int i = 0; i < static_cast<int>(AfStrKnob::COUNT_); ++i) {
        const auto& k = af_str_info(static_cast<AfStrKnob>(i));
        std::printf("%s|%d|%s\n", k.name, static_cast<int>(k.klass), k.def);
    }
}
"""
# The refusals of the engine that need no GPU and no weights, with its own code. Arguments: context, slots, chunk
REFUSALS = r"""
#include "af_knobs.h"
#include "af_kv_split.h"
#include "af_seq_plan.h"
#include <cstdio>
#include <cstdlib>
int main(int, char** a) {
    using namespace nc;
    std::string why;
    if (af_load_env(&why) == 0) why = af_rule_refusal();
    KvsFacts f;     // what the engine finds with Flash on two Sparks
    f.world = 2; f.rdma_active = true; f.rdma_cap = 2u << 20; f.paged = true; f.fitq2 = true; f.dsa_heads = 8; f.dsa_topk = 2048; f.local_heads = 16;
    if (why.empty()) why = kvs_refusal(kvs_config(std::atoi(a[1]), std::atoi(a[2]), std::atoi(a[3])), f);
    if (why.empty()) why = seq_batch_refusal(std::atoi(a[3]), af(AF_TP2_SEQ_TRUNK) != 0);
    std::fputs(why.c_str(), stdout);
}
"""


def compiled(folder, text, *files):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise unittest.SkipTest("no C++ compiler")
    with open(f"{folder}/p.cpp", "w") as f:
        f.write(text)
    r = subprocess.run([cxx, "-std=c++17", "-I" + os.path.join(TREE, "include"), f"{folder}/p.cpp", *(os.path.join(TREE, n) for n in files), "-o", f"{folder}/p"],
                       capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr)
    return f"{folder}/p"


def sources():
    for pat in ("src/*.cu", "src/*.cpp", "src/af/*", "include/*.h"):
        for p in sorted(glob.glob(os.path.join(TREE, pat))):
            with open(p, encoding="utf-8", errors="replace") as f:
                yield os.path.relpath(p, TREE), f.read()


class Registry(unittest.TestCase):
    def setUp(self):
        self.reg = C.load_registry(DEF)

    def test_python_and_cpp_read_the_same(self):
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run([compiled(d, PRINTER, "src/af/af_knobs.cpp")], capture_output=True, text=True, check=True).stdout.splitlines()
        klass, num = ("BOOT", "GRAPH", "RUNTIME"), ("SAME_BITS", "PREFILL_NUM", "DECODE_NUM", "FIX")
        got = {}
        for line in out:
            f = line.split("|")
            got[f[0]] = (klass[int(f[1])], num[int(f[2])], *(int(x) for x in f[3:7])) if len(f) == 7 else (klass[int(f[1])], f[2])
        want = {n: (k.klass, k.numerics, int(k.off), int(k.default), k.lo, k.hi) if k.is_int else (k.klass, k.default) for n, k in self.reg.items()}
        self.assertEqual(got, want)

    def test_speed_knobs_start_off(self):
        """A default that differs from off is only for fixes and for sub-settings of a knob that is itself off."""
        on = [n for n, k in self.reg.items() if k.is_int and k.numerics != "FIX" and k.default != k.off and n != "AF_LOG_KNOBS"]
        self.assertEqual(on, [])

    def test_texts_that_change_tokens(self):
        """The registry has no numerics class for a text knob, so the launcher and the benchmark take it from NUMERIC_TEXT."""
        for n, c in C.NUMERIC_TEXT.items():
            self.assertFalse(self.reg[n].is_int)
            self.assertIn(c, C.NUMERIC)
            self.assertIn(c, self.reg[n].help)
            self.assertEqual((C.can_change({n: "/x"}, self.reg), C.can_change({n: ""}, self.reg)), ([f"{n}=/x ({c})"], []))
        self.assertEqual(C.can_change({"AF_MTP_TRACE_OUT": "/x"}, self.reg), [])

    def test_names_do_not_collide(self):
        self.assertEqual(set(self.reg) & set(C.LAUNCH), set(), "a launcher setting and an engine knob share a name")

    def test_presets_fit_the_registry(self):
        for name in C.preset_names(PRESETS):
            for n, v in C.load_preset(PRESETS, name).values.items():
                if n in self.reg:
                    with self.subTest(name + " " + n):
                        self.assertIsNone(C.check_knob(self.reg[n], v))

    def test_strict_sums_is_in_no_preset(self):
        self.assertEqual((self.reg["AF_STRICT_SUMS"].default, self.reg["AF_STRICT_SUMS"].numerics), ("0", "PREFILL_NUM"))
        self.assertEqual([n for n in C.preset_names(PRESETS) if "AF_STRICT_SUMS" in C.load_preset(PRESETS, n).values], [], "a slow debug switch")


class Refusals(unittest.TestCase):
    """The launcher must find every combination that the engine would refuse, because an engine that stops at the start costs minutes."""
    @classmethod
    def setUpClass(cls):
        cls.reg = C.load_registry(DEF)
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.probe = compiled(cls.dir.name, REFUSALS, "src/af/af_knobs.cpp", "src/af/af_kv_split.cpp")

    def plan(self, cli):
        return C.resolve({k: str(v) for k, v in cli.items()}, {}, {"AF_WORKER": "me@worker.invalid", "AF_MODEL_DIR": "/m"}, self.reg, PRESETS, home="/home/user", root="/repo")

    def engine(self, plan):
        env = {k: v for k, v in C.rank_env(plan, 0, {}) if not k.startswith("NCCL_")}
        return subprocess.run([self.probe, *(plan["settings"][n]["value"] for n in ("AF_CTX", "AF_SLOTS", "AF_CHUNK"))], env=env, capture_output=True, text=True, check=True).stdout

    def test_every_preset_starts(self):
        for name in C.preset_names(PRESETS):
            with self.subTest(name):
                p = self.plan({"AF_PROFILE": name})
                self.assertEqual((p["errors"], self.engine(p)), ([], ""))

    def test_every_arm_of_the_benchmark_starts(self):
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))
        import matrix as mx
        for path in sorted(glob.glob(os.path.join(os.path.dirname(HERE), "bench/matrix/*.json"))):
            m = mx.load(os.path.basename(path)[:-5], self.reg)
            m.env = {k: v for k, v in m.env.items() if k not in m.missing}      # a switch that is still on another branch: the run says so and starts nothing
            for name, env in [("base", {})] + [(a.name, {**a.base_env, **a.env}) for a in m.arms]:
                with self.subTest(m.name + " " + name):
                    p = self.plan({"AF_PROFILE": m.profile, **m.env, **env})
                    self.assertEqual((p["errors"], self.engine(p)), ([], ""))

    def test_both_refuse_the_same(self):
        """Every rule, once through the launcher and once through the engine."""
        self.assertTrue(self.reg.rules)
        for conds, msg in self.reg.rules:
            with self.subTest(msg):
                free = lambda n: next(str(i) for i in range(1, 99) if (n, True, str(i)) not in conds)      # the first number that the rule does not leave out
                p = self.plan({"AF_PROFILE": "turbo", **{n: free(n) if differs else v for n, differs, v in conds}})
                self.assertIn(msg, p["errors"])
                p["errors"].clear()
                self.assertIn(self.engine(p), [m for c, m in self.reg.rules if C.rule_applies(c, lambda n: C.knob(p, n))])


class Hooks(unittest.TestCase):
    def test_reads_go_through_the_registry(self):
        reg, bad = C.load_registry(DEF), []
        for path, text in sources():
            for m in re.finditer(r"\baf(?:_str)?\((AF_[A-Z0-9_]+)\)", text):
                if m[1] not in reg and m[1] != "AF_NAME":
                    bad.append(f"{path}: {m[1]}")
            bad += [f"{path}: getenv of {m[1]}" for m in re.finditer(r'getenv\("(AF_[A-Z0-9_]+)"\)', text) if m[1] != "AF_NEUTRAL"]
        self.assertEqual(sorted(set(bad)), [])

    def test_runtime_knobs_are_not_cached(self):
        reg = C.load_registry(DEF)
        bad = [f"{path}: {m[1]}" for path, text in sources() for m in re.finditer(r"static\s+const\b[^;]*?\baf\((AF_[A-Z0-9_]+)\)", text)
               if m[1] in reg and reg[m[1]].klass == "RUNTIME"]
        self.assertEqual(bad, [], "a RUNTIME knob has to be read at every use")


if __name__ == "__main__":
    unittest.main()
