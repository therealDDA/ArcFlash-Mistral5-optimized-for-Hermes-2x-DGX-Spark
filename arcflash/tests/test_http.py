"""How server/http_server.py starts: with the real server, the real tekken_tokenizer.py and the stand-in packages of fakes/packages.
And lib/af_tokenizer.py, the launcher's check of the same packages."""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
SERVER = os.path.join(REPO, "server")
REFUSED = 78
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="af-http-", dir="/tmp")      # a short path, a Unix socket belongs into it
        self.addCleanup(shutil.rmtree, self.dir)

    def flag(self, name, text=""):
        with open(os.path.join(self.dir, name), "w") as f:
            f.write(text)

    def env(self, **more):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NC_", "HTTP_WORKERS", "MODEL_NAME"))}
        return {**env, "PYTHONPATH": f"{HERE}/fakes/packages:{SERVER}", "PYTHONDONTWRITEBYTECODE": "1", "FAKE_STATE": self.dir, **more}


class Server(Case):
    def start(self, workers=1, **env):
        self.port, self.log = free_port(), os.path.join(self.dir, "log")
        with open(self.log, "w") as f:
            p = subprocess.Popen([sys.executable, f"{SERVER}/http_server.py", "--socket", f"{self.dir}/engine.sock", "--model-dir", "/models/m", "--model-name", "m",
                                  "--host", "127.0.0.1", "--port", str(self.port), "--workers", str(workers)], env=self.env(**env), stdout=f, stderr=f)
        self.addCleanup(p.wait)
        self.addCleanup(p.terminate)
        return p

    def said(self):
        with open(self.log) as f:
            return f.read()

    def until(self, what, seconds=150):
        end = time.time() + seconds
        while not what():
            if time.time() > end:
                self.fail(f"nothing happened in {seconds} s:\n{self.said()}")
            time.sleep(0.05)

    def workers(self, n):
        """The process ids of the workers, once n of them listen"""
        self.until(lambda: self.said().count("server listening") >= n)
        return [int(x) for x in subprocess.run(["pgrep", "-f", f"port {self.port} --workers 1 --reuse-port"], capture_output=True, text=True).stdout.split()]

    def models(self):
        with OPEN(f"http://127.0.0.1:{self.port}/v1/models", timeout=30) as r:
            return json.load(r)["data"][0]["id"]

    def test_no_start_without_the_official_tokenizer(self):
        """With one process and with several, also in upstream's launchers and in neutral mode: nothing here asks for either"""
        for fault in ("no_packages", "old_tokenizer"):
            self.flag(fault)
            for workers in (1, 3):
                p = self.start(workers)
                self.assertEqual(p.wait(60), REFUSED, self.said())
                self.assertIn("ERROR: the official tokenizer of /models/m did not load", self.said())
                self.assertIn("NC_ALLOW_FALLBACK_TOKENIZER=1", self.said())
                self.assertNotRegex(self.said(), "respawning|listening")
            os.unlink(os.path.join(self.dir, fault))

    def test_the_owner_can_allow_the_replacement(self):
        self.flag("old_tokenizer")
        self.start(2, NC_ALLOW_FALLBACK_TOKENIZER="1")
        self.workers(2)
        self.assertEqual(self.models(), "m")
        self.assertIn("using pure-Python fallback", self.said())
        p = self.start(1, NC_ALLOW_FALLBACK_TOKENIZER="yes")
        self.assertEqual(p.wait(60), REFUSED, "only 1 allows it")

    def test_a_crashed_worker_comes_back_and_a_refusing_one_does_not(self):
        p = self.start(2)
        a, b = self.workers(2)
        self.assertIn("Loaded official", self.said())
        os.kill(a, signal.SIGKILL)
        self.assertEqual(len(self.workers(3)), 2, "it was started again")
        self.assertEqual(self.said().count("respawning"), 1)
        # Somebody breaks the installation: the worker that still runs has the right tokenizer and goes on alone
        self.flag("old_tokenizer")
        os.kill(b, signal.SIGKILL)
        self.until(lambda: "ERROR: the official tokenizer" in self.said())
        time.sleep(1)
        self.assertIsNone(p.poll())
        self.assertEqual(self.said().count("ERROR: the official tokenizer"), 1, "it is not started over and over")
        self.assertEqual(self.models(), "m")
        for x in self.workers(3):
            os.kill(x, signal.SIGKILL)
        self.assertEqual(p.wait(60), REFUSED, self.said())

    def test_stop(self):
        p = self.start(2)
        self.workers(2)
        p.terminate()
        self.assertEqual(p.wait(60), 0, self.said())


class Check(Case):
    def check(self, *args, **env):
        p = subprocess.run([sys.executable, f"{ROOT}/lib/af_tokenizer.py", "/models/m", *args], env=self.env(**env), capture_output=True, text=True, timeout=120)
        got = re.fullmatch(r"af_tokenizer (PASS|WARN|FAIL) (.+)\n", p.stdout)
        self.assertTrue(got, f"one line and nothing else: {p.stdout!r} {p.stderr!r}")
        return got.groups()

    def test_what_it_finds(self):
        for fault, allowed, kind, text in ((None, "", "PASS", "writes this model's prompts, with tools and reasoning"),
                                           ("other_json", "", "PASS", "writes this model's prompts, with tools and reasoning"),
                                           ("no_packages", "", "FAIL", "cannot run the server: ModuleNotFoundError: No module named 'mistral_common'. See guide/INSTALL.md"),
                                           ("no_packages", "1", "WARN", "The server uses the replacement and gives worse answers"),
                                           ("old_tokenizer", "", "FAIL", r"cannot read /models/m/tekken.json: .*Unknown version: v15\). Install 'mistral-common"),
                                           ("old_tokenizer", "0", "FAIL", "Unknown version: v15"),
                                           ("old_tokenizer", "1", "WARN", "Unknown version: v15.*gives worse answers"),
                                           ("no_effort", "", "FAIL", "leaves out the reasoning effort of a chat"),
                                           ("no_cv2", "", "WARN", "every request with a picture will fail: ModuleNotFoundError: No module named 'cv2'")):
            with self.subTest(fault=fault, allowed=allowed):
                if fault:
                    self.flag(fault)
                got = self.check(*([allowed] if allowed else []))
                self.assertEqual(got[0], kind, got[1])
                self.assertRegex(got[1], text)
                if fault:
                    os.unlink(os.path.join(self.dir, fault))

    def test_reasoning_that_the_owner_leaves_out_is_no_fault_of_the_package(self):
        self.assertEqual(self.check(NC_DROP_OLD_REASONING="1")[0], "PASS")


if __name__ == "__main__":
    unittest.main()
