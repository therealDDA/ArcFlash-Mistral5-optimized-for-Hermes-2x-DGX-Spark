"""arcflash/bench/gpu-tests.sh with a fake docker and a fake nvidia-smi: it must not disturb a machine that serves another model."""
import os
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "gpu-tests.sh")

DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE/calls"
case "$1" in
  image) exit 0 ;;
  kill) touch "$FAKE/killed"; exit 0 ;;
  run)
    case "$*" in *"/b/test_kernels --list"*) printf 'Suites\nalpha\nbeta\n'; exit 0 ;; esac
    [ ! -f "$FAKE/during" ] || . "$FAKE/during"
    exit 0 ;;
esac
exit 1
"""
SMI = '#!/usr/bin/env bash\n[ ! -f "$FAKE/smi-broken" ] || exit 9\ncat "$FAKE/users"\n'


def put(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


class GpuTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="af-gputests-")
        self.addCleanup(shutil.rmtree, self.d, True)
        for name, text in (("docker", DOCKER), ("nvidia-smi", SMI), ("sleep", "#!/bin/sh\nexec /bin/sleep 0.05\n")):
            put(f"{self.d}/bin/{name}", text, 0o755)
        for prog in ("test_kernels", "af/moe", "af/bench_layers"):
            put(f"{self.d}/build/{prog}", "", 0o755)
        put(f"{self.d}/users", "")
        self.memory(100)

    def memory(self, gib):
        put(f"{self.d}/meminfo", f"MemTotal: 125829120 kB\nMemAvailable: {gib * 1048576} kB\n")

    def during(self, text):
        """Shell lines that the fake container runs, with $* the whole command line."""
        put(f"{self.d}/during", text)

    def run_it(self, *args):
        env = dict(os.environ, PATH=f"{self.d}/bin:{os.environ['PATH']}", FAKE=self.d, ARCFLASH_MEMINFO=f"{self.d}/meminfo", TMPDIR=self.d)
        p = subprocess.run(["bash", SCRIPT, "img", "--build", f"{self.d}/build", "--out", f"{self.d}/out", *args], env=env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        self.out = p.stdout
        return p.returncode

    def calls(self, kind="run"):
        try:
            with open(f"{self.d}/calls") as f:
                return [c for c in f.read().splitlines() if c.split()[0] == kind]
        except FileNotFoundError:
            return []

    def test_idle_machine(self):
        self.assertEqual(self.run_it("--parts", "kernels"), 0, self.out)
        self.assertIn("2 passed, 0 failed, 0 over the time limit, 0 not started", self.out)
        self.assertEqual(len(self.calls()), 3)
        for c in self.calls():
            for want in ("--name af-gputest-", "--pull never", "--oom-score-adj 1000", "--network none", ":/b:ro"):
                self.assertIn(want, c)
        self.assertEqual(self.calls("kill"), [])

    def test_refuses_a_gpu_in_use(self):
        put(f"{self.d}/users", "4711, /opt/other/engine\n")
        for extra in ([], ["--list"], ["--parts", "bench"]):
            self.assertEqual(self.run_it(*extra), 2, self.out)
            self.assertIn("4711, /opt/other/engine", self.out)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.run_it("--ignore-busy", "--parts", "kernels"), 0, self.out)
        self.assertIn("no time is valid", self.out)

    def test_refuses_when_nobody_can_tell(self):
        put(f"{self.d}/smi-broken", "")
        self.assertEqual(self.run_it("--parts", "kernels"), 2, self.out)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.run_it("--no-gpu", "--parts", "kernels"), 0, self.out)
        self.assertNotIn("--gpus", " ".join(self.calls()))

    def test_refuses_without_memory(self):
        self.memory(47)
        self.assertEqual(self.run_it("--parts", "kernels"), 2, self.out)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.run_it("--list", "--parts", "kernels"), 0, self.out)      # listing needs less
        self.memory(5)
        put(f"{self.d}/calls", "")
        self.assertEqual(self.run_it("--list", "--parts", "kernels"), 2, self.out)
        self.assertEqual(self.calls(), [])

    def test_stops_when_a_model_starts_between_two_parts(self):
        self.during('case "$*" in *"--suites alpha"*) echo "4711, /opt/other/engine" > "$FAKE/users" ;; esac\n')
        self.assertEqual(self.run_it("--parts", "kernels"), 1, self.out)
        self.assertIn("STOP before beta: other programs use the GPU", self.out)
        self.assertIn("1 passed, 0 failed, 0 over the time limit, 1 not started", self.out)
        self.assertFalse(any("beta" in c for c in self.calls()))

    def test_ends_its_own_container_when_memory_runs_out(self):
        self.during('echo "MemAvailable: 3145728 kB" > "$FAKE/meminfo"\n'
                    'for _ in $(seq 400); do [ ! -f "$FAKE/killed" ] || exit 137; /bin/sleep 0.05; done\n')
        self.assertEqual(self.run_it("--parts", "kernels"), 1, self.out)
        kills = self.calls("kill")
        self.assertEqual(len(kills), 1, kills)
        self.assertIn(f"--name {kills[0].split()[1]} ", next(c for c in self.calls() if "--suites alpha" in c))
        self.assertIn("only 3 GiB of memory were free", self.out)
        self.assertIn("STOP before beta: only 3 GiB", self.out)

    def test_verdicts(self):
        self.during('case "$*" in *"--suites alpha"*) echo "[FAIL] x"; exit 1 ;; *"--suites beta"*) exit 124 ;; esac\n')
        self.assertEqual(self.run_it("--parts", "kernels,bench"), 1, self.out)
        self.assertIn("1 passed, 1 failed, 1 over the time limit, 0 not started", self.out)
        self.assertIn("Look at: alpha beta", self.out)
        self.assertEqual(self.run_it("--limit", "0"), 2, self.out)                      # timeout 0 would mean no limit


if __name__ == "__main__":
    unittest.main()
