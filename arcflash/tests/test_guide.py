"""The commands of the guides: every one is read out of the text and tried as far as that is possible without the machines.
ARCFLASH_TREE=<other tree> takes the list of switches from that tree."""
import contextlib
import glob
import io
import os
import re
import shlex
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
sys.path[:0] = [HERE, os.path.join(ROOT, "bench"), os.path.join(ROOT, "lib")]
import ab  # noqa: E402
import af_config  # noqa: E402
import matrix as mx  # noqa: E402
import suites  # noqa: E402

KNOBS = os.path.join(os.environ.get("ARCFLASH_TREE") or REPO, "include/af_knobs.def")
GUIDES = [f"{REPO}/README.md", f"{REPO}/AGENTS.md"] + sorted(glob.glob(f"{ROOT}/guide/*.md"))
SCRIPT = re.compile(r"^(?:\./(?:start|stop)-arcflash\.sh|arcflash/(?:[\w-]+/)*[\w-]+\.(?:sh|py))$")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def commands():
    """(guide, words) of every command of this project, in code blocks and between backticks"""
    for g in GUIDES:
        blocks = []
        rest = re.sub(r"```(?:\w*)\n(.*?)```", lambda m: blocks.append(m[1].replace("\\\n", " ")) or "", read(g), flags=re.S)
        lines = [x for b in blocks for x in b.splitlines()] + re.findall(r"`([^`\n]+)`", rest)
        names = dict(re.findall(r"^(RUNTIME)=(\S+)$", "\n".join(lines), re.M))
        for line in lines:
            line = re.sub(r'"?\$\((arcflash/[^)]*)\)"?', r"x \1", line.replace("$AB ", "arcflash/bench/ab.py ").replace("\\|", "|"))
            for k, v in names.items():
                line = line.replace("$" + k, v)
            try:
                words = shlex.split(line, comments=True)
            except ValueError:
                words = shlex.split(line.replace("'", "").replace('"', ""), comments=True)
            at = [i for i, w in enumerate(words) if SCRIPT.match(w.rstrip(";")) and w.rstrip(";") != "arcflash/local.sh"]
            for i, j in zip(at, at[1:] + [len(words)]):
                cut = next((k for k in range(i, j) if words[k] in ("|", "&", "&&", "||", ";", "2>&1", "until", "in") or words[k].endswith(";")), j)
                more = [words[cut].rstrip(";")] if cut < j and words[cut].endswith(";") and len(words[cut]) > 1 else []
                yield os.path.basename(g), [words[i].rstrip(";"), *words[i + 1:cut], *(more if cut > i else [])]


class Guide(unittest.TestCase):
    def test_blocks_parse(self):
        for g in GUIDES:
            for m in re.finditer(r"```bash\n(.*?)```", read(g), re.S):
                r = subprocess.run(["bash", "-n"], input=m[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.assertEqual((r.returncode, r.stdout), (0, ""), f"{os.path.basename(g)}:\n{m[1]}")

    def test_options(self):
        """Each option of a command is one that the script or a file that it loads knows."""
        n = 0
        boot = read(f"{ROOT}/lib/boot.sh")
        for guide, (script, *args) in commands():
            path = os.path.join(REPO, script)
            self.assertTrue(os.path.isfile(path), f"{guide}: {script}")
            text = read(path) + (boot if "-arcflash.sh" in script or script.endswith("supervise.sh") else "")
            for a in args:
                if a.startswith("--"):
                    n += 1
                    with self.subTest(guide, command=f"{script} {' '.join(args)}"):
                        self.assertRegex(text, r"(?<![\w-])%s(?![\w-])" % re.escape(a.split("=")[0]))
        self.assertGreater(n, 40)

    def test_benchmarks(self):
        """Matrices, arms, suites, presets and settings of every ab.py command"""
        reg = af_config.load_registry(KNOBS)
        n = 0
        for guide, (script, *args) in commands():
            if not script.endswith("bench/ab.py") or not args or args[0] not in ("plan", "run", "solo") or "FOLDER" in args or "MATRIX" in args:
                continue
            n += 1
            args = [x.replace("AF_...=0", "AF_AR_TRAIN=0").replace("$U", "0" * 12).replace("$A", "1" * 12) for x in args]
            with self.subTest(guide, command=" ".join(args)):
                err = io.StringIO()
                try:
                    with contextlib.redirect_stderr(err):
                        a = ab.parser().parse_args(args)
                except SystemExit:
                    self.fail(err.getvalue())
                if a.cmd == "solo":
                    self.assertTrue(suites.expand(a.suites))
                    self.assertIn(a.what[0], af_config.preset_names(f"{ROOT}/presets"))
                else:
                    m = mx.load(a.what[0], reg)
                    ran, missing = ab.choose(m, a, reg)
                    self.assertTrue(ran or missing)
                    self.assertTrue(ab.show_plan(m, ran, missing, "x"))
                    if a.what[0] == "ablation" and a.arms:       # RUNTIME, and the ones that the guide says need a start
                        self.assertEqual({x.runtime for x in ran}, {"no-seq" not in a.arms} if ran else set(), {x.name: x.runtime for x in ran})
        self.assertGreater(n, 12)

    def test_hours_of_the_matrices(self):
        """The table of step 13 against the estimate, with every switch that the matrices name"""
        reg = af_config.load_registry(KNOBS)
        text = read(f"{ROOT}/guide/CLUSTER_DAY.md")
        names, hours = (re.findall(r"[^|\s][^|]*[^|\s]", re.search(rf"^\| {t} \|(.*)\|$", text, re.M)[1]) for t in ("Matrix", "Hours"))
        self.assertEqual(len(names), len(hours))
        total = 0
        for name, h in zip((n.strip("`") for n in names), hours):
            m = mx.load(name, reg)
            if any(x.missing for x in m.arms):
                self.skipTest(f"this tree has no {', '.join(sorted({k for x in m.arms for k in x.missing}))} yet")
            total += ab.estimate(m, m.arms)["minutes"] / 60
            self.assertAlmostEqual(ab.estimate(m, m.arms)["minutes"] / 60, float(h), delta=0.15, msg=name)
        self.assertAlmostEqual(total, float(re.search(r"takes about (\d+) hours in all", text)[1]), delta=0.7)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("flock"), "the launcher needs Linux")
class Start(unittest.TestCase):
    def test_every_start_command_resolves(self):
        """./start-arcflash.sh with the arguments of the guides, as a dry run that contacts nothing"""
        import lab
        box = lab.Lab()
        self.addCleanup(box.close)
        used = {n for _, c in commands() for n in re.findall(r"AF_[A-Z0-9_]+", " ".join(c))}
        shutil.rmtree(box.engine)
        reg = lab.KNOBS + "".join(f'AF_KNOB({n}, BOOT, SAME_BITS, 0, 0, 0, 1000000, "x")\n' for n in sorted(used - set(af_config.LAUNCH)) if n not in lab.KNOBS)
        engine = os.path.basename(lab.make_dist(f"{box.repo}/arcflash/dist", knobs=reg))
        lab.write(f"{box.repo}/include/af_knobs.def", reg)
        seen = set()
        for guide, (script, *args) in commands():
            args = tuple(x.replace("$U", engine).replace("$A", engine) for x in args)
            if script != "./start-arcflash.sh" or args in seen:
                continue
            seen.add(args)
            with self.subTest(guide, args=args):
                box.forget()
                self.assertEqual(box.start(*args, *(() if "--check" in args else ("--offline",))), 0, box.out)
                self.assertEqual(box.runs(), [])
                self.assertIn("nothing was changed" if "--check" in args else "docker run -d", box.out)
        self.assertGreater(len(seen), 8)


if __name__ == "__main__":
    unittest.main()
