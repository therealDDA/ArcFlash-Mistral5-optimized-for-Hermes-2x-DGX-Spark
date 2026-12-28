"""The scripts as text: every shell file and every Python snippet inside one has to parse, and run.sh must not pass without tests."""
import glob
import os
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
QUOTED = r"'((?:[^']|'\\'')*)'"


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def shell_files():
    out = [f"{REPO}/start-arcflash.sh", f"{REPO}/stop-arcflash.sh"] + glob.glob(f"{ROOT}/**/*.sh", recursive=True) + glob.glob(f"{ROOT}/*.example")
    for p in filter(os.path.isfile, glob.glob(f"{HERE}/fakes/*")):
        if re.match(r"#!.*\b(ba)?sh\b", read(p)):
            out.append(p)
    return sorted(out)


def snippets(text):
    """(first line, code) of `python3 -c '...'`, `af_py -c '...'` and `af_json FILE '...'`"""
    for m in re.finditer(r"""(?:af_json "[^"\n]*"|(?:python3?|af_py|"\$af_python"|"\$AF_PYTHON")(?: -[A-Za-z]+)*? -c) """ + QUOTED, text):
        yield text.count("\n", 0, m.start()) + 1, m.group(1).replace("'\\''", "'")
    for m in re.finditer(r"python3?\b[^\n]*<<-?'(\w+)'[^\n]*\n(.*?)\n\1\n", text, re.S):
        yield text.count("\n", 0, m.start()) + 1, m.group(2)


class Scripts(unittest.TestCase):
    def test_shell_files_parse(self):
        files = shell_files()
        self.assertGreater(len(files), 15)
        for p in files:
            with self.subTest(os.path.relpath(p, REPO)):
                r = subprocess.run(["bash", "-n", p], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_python_inside_shell_parses(self):
        """A snippet with a syntax error printed nothing, and the line that wanted its answer went on with an empty one."""
        n = 0
        for p in shell_files():
            for line, code in snippets(read(p)):
                n += 1
                with self.subTest(f"{os.path.relpath(p, REPO)}:{line}"):
                    compile(code, "snippet", "exec")
        boot = read(f"{ROOT}/lib/boot.sh")
        self.assertEqual(len(re.findall(r'\baf_json "', boot)), len(re.findall(r'\baf_json "[^"\n]*" ' + QUOTED, boot)), "a call that this test cannot read")
        self.assertGreater(n, 15)

    def test_shellcheck(self):
        tool = shutil.which("shellcheck")
        if not tool:
            self.skipTest("shellcheck is not installed")
        # Names that another file defines or uses (SC2154, SC2034), arrays that are filled by name (SC2178, SC2128), a format string with a
        # fixed number of words behind it (SC2183), names of adapters from ls (SC2010).
        r = subprocess.run([tool, "-x", "-S", "warning", "-s", "bash", "-e", "SC2154,SC2034,SC2178,SC2128,SC2183,SC2010", "-P", ROOT,
                            *[p for p in shell_files() if not p.endswith(".example")]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_recursive_delete_quotes_its_paths(self):
        """The one mistake that cannot be taken back"""
        for p in shell_files():
            for i, line in enumerate(read(p).splitlines(), 1):
                if re.search(r"\brm -[a-z]*r", line) and not line.lstrip().startswith("#"):
                    with self.subTest(f"{os.path.relpath(p, REPO)}:{i}"):
                        self.assertNotRegex(re.sub(r'"[^"]*"|' + QUOTED, "", line), r"\$", line)

    def test_a_running_benchmark_is_recognized(self):
        pattern = re.search(r"pgrep -f " + QUOTED + r" >/dev/null 2>&1; then af_check \"\$sw_busy_level\"", read(f"{ROOT}/swap.sh")).group(1)
        for want, line in ((True, "python3 arcflash/bench/ab.py run moe"), (True, "python3 ab.py run moe"), (True, "/usr/bin/python3.12 -u /x/arcflash/bench/ab.py solo max"),
                           (True, "python3 arcflash/bench/ab.py --results /x run --resume /y"), (True, "python3 arcflash/bench/ab.py stop turbo"),
                           (False, "python3 arcflash/bench/ab.py report /x"), (False, "python3 arcflash/bench/ab.py sheet /x"),
                           (False, "vim arcflash/bench/ab.py"), (False, "python3 arcflash/bench/lab.py run"), (False, "python3 arcflash/bench/ab.py plan moe")):
            with self.subTest(line):
                r = subprocess.run(["grep", "-qE", "--", pattern], input=line, text=True)
                self.assertEqual(r.returncode == 0, want)


class RunSh(unittest.TestCase):
    def go(self, **files):
        d = tempfile.mkdtemp(prefix="af-run-")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        shutil.copy(f"{HERE}/run.sh", d)
        for name, text in files.items():
            with open(f"{d}/{name}.py", "w") as f:
                f.write(text)
        return subprocess.run(["bash", f"{d}/run.sh"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_result(self):
        test = "import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.assertTrue({})\n"
        r = self.go(test_one=test.format(True), test_launcher=test.format(True))
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(self.go(test_one=test.format(False)).returncode, 1)
        self.assertEqual(self.go(test_launcher=test.format(False)).returncode, 1)

    def test_no_tests_are_no_success(self):
        for text in ("", "import no_such_module_af\n"):
            with self.subTest(text):
                r = self.go(test_launcher=text)
                self.assertNotEqual(r.returncode, 0, r.stdout)


if __name__ == "__main__":
    unittest.main()
