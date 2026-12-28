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


def sources():
    for pat in ("src/*.cu", "src/*.cpp", "src/af/*", "include/*.h"):
        for p in sorted(glob.glob(os.path.join(TREE, pat))):
            with open(p, encoding="utf-8", errors="replace") as f:
                yield os.path.relpath(p, TREE), f.read()


class Registry(unittest.TestCase):
    def setUp(self):
        self.reg = C.load_registry(DEF)

    def test_python_and_cpp_read_the_same(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("no C++ compiler")
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/p.cpp", "w") as f:
                f.write(PRINTER)
            r = subprocess.run([cxx, "-std=c++17", "-I" + os.path.join(TREE, "include"), f"{d}/p.cpp", os.path.join(TREE, "src/af/af_knobs.cpp"), "-o", f"{d}/p"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = subprocess.run([f"{d}/p"], capture_output=True, text=True, check=True).stdout.splitlines()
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

    def test_names_do_not_collide(self):
        self.assertEqual(set(self.reg) & set(C.LAUNCH), set(), "a launcher setting and an engine knob share a name")

    def test_presets_fit_the_registry(self):
        for name in C.preset_names(PRESETS):
            for n, v in C.load_preset(PRESETS, name).values.items():
                if n in self.reg:
                    with self.subTest(name + " " + n):
                        self.assertIsNone(C.check_knob(self.reg[n], v))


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
