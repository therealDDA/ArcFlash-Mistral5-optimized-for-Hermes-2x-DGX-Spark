"""NOTICE, CREDITS.md, licenses/ and the "Modified for ArcFlash" lines. The comparison with upstream needs git and upstream's commit."""
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
import af_config as C  # noqa: E402

BASE = "8300e537c9aa4bb173a377a2aa1d9ed9573b34b1"
MARK = "Modified for ArcFlash"
CODE = (".cu", ".cuh", ".cpp", ".c", ".h", ".py", ".sh", ".def")
NEVER = re.compile(r"^(README\.md|CHANGELOG\.md|LICENSE|start.*\.sh|stop.*\.sh|start\.bat|scripts/.*|docker/.*|assets/.*|tests/.*\.py)$")
OURS = {"start-arcflash.sh", "stop-arcflash.sh"}


def git(*a):
    try:
        r = subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, timeout=60)
    except OSError:
        return None
    return r.stdout if r.returncode == 0 else None


def read(p):
    with open(os.path.join(REPO, p), encoding="utf-8", errors="replace") as f:
        return f.read()


class Texts(unittest.TestCase):
    def test_every_license_file_is_named(self):
        notice = read("NOTICE")
        for n in sorted(os.listdir(os.path.join(REPO, "licenses"))):
            self.assertIn("licenses/" + n, notice)
        for n in re.findall(r"licenses/([\w.-]*\w)", notice):
            self.assertTrue(os.path.isfile(os.path.join(REPO, "licenses", n)), n)
        self.assertIn(BASE, notice)

    def test_credited_switches_exist(self):
        """A row in CREDITS.md names the switch an idea became. The name has to be in the registry, or in max.conf until that work is merged."""
        known = set(C.LAUNCH) | set(C.load_registry(os.path.join(REPO, "include/af_knobs.def")))
        known |= {n for p in C.preset_names(os.path.join(REPO, "arcflash/presets")) for n in C.load_preset(os.path.join(REPO, "arcflash/presets"), p).values}
        text = read("CREDITS.md")
        self.assertLessEqual(set(re.findall(r"`(AF_[A-Z0-9_]+)", text)) - {"AF_"}, known | {"AF_MOE_CHASE"})

    def test_guide_names_real_settings(self):
        known = set(C.LAUNCH) | set(C.load_registry(os.path.join(REPO, "include/af_knobs.def"))) | {"AF_NEUTRAL", "AF_MOE_M128", "AF_TP2_SEQ_TRUNK", "AF_KV_SPLIT"}
        d = os.path.join(REPO, "arcflash/guide")
        for p in [".github/README.md"] + ["arcflash/guide/" + n for n in sorted(os.listdir(d))]:
            text = read(p)
            self.assertLessEqual(set(re.findall(r"\b(AF_[A-Z0-9_]*[A-Z0-9])\b", text)), known, p)
            for link in re.findall(r"\]\((?!https?:)([^)#]+)", text):
                self.assertTrue(os.path.exists(os.path.join(REPO, os.path.dirname(p), link)), f"{p}: {link}")
            for n in re.findall(r"(?<![\w/])(arcflash/[\w/.-]*\w\.(?:sh|py|service|conf|example))", text):
                self.assertTrue(n == "arcflash/local.sh" or os.path.exists(os.path.join(REPO, n)), f"{p}: {n}")

    def test_no_private_data(self):
        private = re.compile(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+|/Users/|(?<![\w}])/home/(?!u\b|user\b)")
        for top in ("arcflash", ".github", "licenses"):
            for d, dirs, files in os.walk(os.path.join(REPO, top)):
                dirs[:] = [x for x in dirs if x not in ("state", "dist", "archive", "results", "__pycache__")]
                for n in files:
                    if n not in ("local.sh", os.path.basename(__file__)):
                        p = os.path.relpath(os.path.join(d, n), REPO)
                        self.assertIsNone(private.search(read(p)), p)


class Upstream(unittest.TestCase):
    def setUp(self):
        if git("cat-file", "-e", BASE + "^{commit}") is None:
            self.skipTest("no git history")
        # The newest upstream state that is part of this branch
        self.base = (git("merge-base", "HEAD", "mia/main") or BASE).strip()
        self.changed = [line.split("\t") for line in git("diff", "--name-status", "--no-renames", self.base, "--").splitlines()]

    def test_modified_files_say_so(self):
        missing = [p for s, p in self.changed if s == "M" and p.endswith(CODE) and MARK not in "\n".join(read(p).splitlines()[:60])]
        self.assertEqual(missing, [], f'add the line "// {MARK} (2026), see NOTICE." below the first comment block')

    def test_upstream_launchers_and_docs_are_untouched(self):
        self.assertEqual([p for s, p in self.changed if p not in OURS and NEVER.match(p) and s in "MD"], [])


if __name__ == "__main__":
    unittest.main()
