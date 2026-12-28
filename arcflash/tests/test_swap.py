"""arcflash/swap.sh against the fake pair of lab.py and a fake other model (fakes/other-model). The launcher that it calls is the real one.

And server/http_server.py: a request for the model that is not loaded gets an error that names the loaded one."""
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from http.client import HTTPResponse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
import af_weights  # noqa: E402
from lab import REPO, Lab, write  # noqa: E402

SWAPPED, REFUSED, RESTORED, LOST = 0, 2, 10, 20


def shard(path, cut=0):
    h = json.dumps({"a": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}).encode()
    data = len(h).to_bytes(8, "little") + h + b"x" * 64
    with open(path, "wb") as f:
        f.write(data[:len(data) - cut])


def disk(sysfs, path, name="pci0/nvme/nvme0/nvme0n1/nvme0n1p2"):
    """Makes the file system of `path` a partition with this name in a sysfs tree."""
    dev = os.stat(path).st_dev
    os.makedirs(f"{sysfs}/devices/{name}", exist_ok=True)
    os.makedirs(f"{sysfs}/dev/block", exist_ok=True)
    link = f"{sysfs}/dev/block/{os.major(dev)}:{os.minor(dev)}"
    if os.path.islink(link):
        os.unlink(link)
    os.symlink(f"../../devices/{name}", link)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("flock") and shutil.which("setsid"), "runs in the dev container")
class Swap(unittest.TestCase):
    def setUp(self):
        self.lab = lab = Lab()
        self.addCleanup(lab.close)
        self.other = f"{lab.fakes}/other-model"
        for r in (0, 1):
            for n in (1, 2):
                shard(f"{lab.model[r]}/c-{n}.safetensors")
            shutil.copytree(lab.model[r], f"{lab.dir}/other{r}")
            write(f"{lab.dir}/recipe{r}/start.sh", "#")
            disk(f"{lab.state}/node{r}/sys", lab.dir)
            for d in ("tensorfold-spill", "dsv41-tensorfold-spill"):
                home = f"{lab.state}/node{r}/home/.cache/{d}"
                write(f"{home}/.keep", "k")
                write(f"{home}/run-1/block", "x" * 5000)
                write(f"{home}/index", "x")
        # Rank 1 has the engine and the image already, as after arcflash/ship.sh
        eid = os.path.basename(lab.engine)
        shutil.copytree(lab.engine, f"{lab.state}/node1/home/.cache/arcflash-m5/engines/{eid}")
        shutil.copy(f"{lab.state}/node0/images.json", f"{lab.state}/node1/images.json")
        for r in (0, 1):
            lab.image("other:1", r)
        lab.flag("other_port", str(lab.http_port))
        self.settings = {
            "AF_OTHER_NAME": "oldmodel", "AF_OTHER_MODEL_ID": "Other-Model-1", "AF_OTHER_HEALTH": f"http://127.0.0.1:{lab.http_port}/health",
            "AF_OTHER_START": f"{self.other} start", "AF_OTHER_STOP": f"cd {lab.dir} && {self.other} stop", "AF_OTHER_CONTAINERS": "other-tf other-vision", "AF_OTHER_IMAGES": "other:1",
            "AF_OTHER_FILES": f"{lab.dir}/recipe0/start.sh:{lab.dir}/other0", "AF_OTHER_WORKER_FILES": f"{lab.dir}/other1", "AF_OTHER_TIMEOUT": "30", "AF_SWAP_QUIET": "0",
            "AF_OTHER_HOLD": f"touch {lab.state}/hold", "AF_OTHER_RELEASE": f"rm -f {lab.state}/hold"}
        with open(f"{lab.repo}/arcflash/local.sh") as f:
            self.base = f.read()
        self.local()

    def local(self, **more):
        d = {**self.settings, **more}
        write(f"{self.lab.repo}/arcflash/local.sh", self.base + "".join(f"{k}='{v}'\n" for k, v in d.items()))

    ENV = {"ARCFLASH_WORKER_WAIT": "3", "ARCFLASH_MEM_WAIT": "8", "SSH_AUTH_SOCK": "/tmp/agent-of-a-login"}

    def swap(self, *args, expect=SWAPPED):
        rc = self.lab.run("arcflash/swap.sh", *args, env=self.ENV)
        self.assertEqual(rc, expect, self.lab.out)
        return self.lab.out

    def begin(self, *args):
        """Runs it in the background in its own session, as a terminal would."""
        p = subprocess.Popen(["bash", f"{self.lab.repo}/arcflash/swap.sh", *args], env=self.lab.env(**self.ENV), cwd=self.lab.dir, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        self.addCleanup(p.stdout.close)
        return p

    def old(self):
        """The other model serves."""
        subprocess.run([self.other, "start"], env=self.lab.env(), check=True)
        self.until(lambda: self.starts() and os.path.exists(f"{self.lab.state}/other_pid"))
        self.lab.forget()

    def starts(self):
        try:
            return os.path.getsize(f"{self.lab.state}/other_starts")
        except OSError:
            return 0

    def until(self, test, seconds=180, what=""):
        end = time.time() + seconds
        while not test():
            self.assertLess(time.time(), end, what or self.log())
            time.sleep(0.05)

    def log(self):
        try:
            with open(f"{self.lab.repo}/arcflash/state/swap.txt") as f:
                return f.read()
        except OSError:
            return ""

    def record(self, key="result"):
        try:
            with open(f"{self.lab.repo}/arcflash/state/swap.json") as f:
                return json.load(f).get(key)
        except (OSError, ValueError):
            return None

    def boxes(self):
        return [sorted(n for n, c in self.lab.containers(r).items() if c["State"]["Running"]) for r in (0, 1)]

    def touched(self):
        """Docker calls that change something, and commands of the other model."""
        return [a for _, a in self.lab.calls() if a[0] == "docker" and a[1] in ("run", "stop", "rm", "kill")]

    OLD, NEW = [["other-tf"]] * 2, [["arcflash-m5"]] * 2

    # --- the good way ---------------------------------------------------------------------------------------------------
    def test_there_and_back(self):
        self.old()
        out = self.swap("mistral", "--dry-run")
        self.assertIn("nothing was changed", out)
        self.assertEqual((self.touched(), self.boxes(), self.record()), ([], self.OLD, None))
        told = r"the swap deletes the saved sessions in .*: rank 0 tensorfold-spill: \d+ MiB, dsv41-tensorfold-spill: \d+ MiB; rank 1 tensorfold-spill: \d+ MiB, "
        self.assertRegex(out, told)
        out = self.swap("mistral")
        self.assertRegex(out[:out.index("stopping oldmodel")], told)
        for want in ("no request was in flight for 0 s", "holding oldmodel", "oldmodel is gone from both nodes", "2 shards as in the index", "without the agent of this login",
                     "expected free memory after the other model has stopped: 118.6 and 118.6 GiB", "mistral serves now"):
            self.assertIn(want, out)
        self.assertEqual((self.boxes(), self.record()), (self.NEW, "swapped"))
        for r in (0, 1):
            for d in ("tensorfold-spill", "dsv41-tensorfold-spill"):
                self.assertEqual(os.listdir(f"{self.lab.state}/node{r}/home/.cache/{d}"), [".keep"], "dotfiles stay")
        self.assertIn("already serves", self.swap("mistral"))
        self.assertIn("mistral     rank 0: arcflash-m5;rank 1: arcflash-m5", self.swap("status"))
        out = self.swap("oldmodel")
        self.assertIn("oldmodel serves now", out)
        self.assertEqual((self.boxes(), self.record()), (self.OLD, "swapped"))
        self.assertFalse(os.path.exists(f"{self.lab.state}/hold"), "the hold is over")
        self.assertIn("mistral to oldmodel", self.swap("status"))

    # --- nothing is touched ----------------------------------------------------------------------------------------------
    def refused(self, *want, args=("mistral",)):
        out = self.swap(*args, expect=REFUSED)
        for w in want:
            self.assertIn(w, out)
        self.assertIn("nothing was touched", out)
        self.assertEqual((self.touched(), self.boxes()), ([], self.OLD), out)
        self.assertEqual(self.starts(), 1)
        self.assertFalse(os.path.exists(f"{self.lab.state}/hold"))
        return out

    def test_weights_have_to_be_complete_and_on_nvme(self):
        lab = self.lab
        self.old()
        shard(f"{lab.model[1]}/c-2.safetensors", cut=7)
        self.refused("rank 1", "1 of 2 shards have a wrong length, first c-2.safetensors")
        os.unlink(f"{lab.model[1]}/c-2.safetensors")
        self.refused("1 of 2 shards missing, first c-2.safetensors")
        shard(f"{lab.model[1]}/c-2.safetensors")
        shutil.rmtree(f"{lab.dir}/other1")
        self.refused("other1 is missing")           # what is needed for the way back counts too
        shutil.copytree(f"{lab.dir}/other0", f"{lab.dir}/other1")
        disk(f"{lab.state}/node1/sys", lab.dir, "pci0/usb2/2-1/block/sda/sda1")
        self.assertRegex(self.refused("other1: 2 shards as in the index, 0.0 GiB on the disk sda1 on USB, not on the internal NVMe disk"), r"has \d+ GiB free and is not on")

    def test_settings_worker_and_foreign_models(self):
        lab = self.lab
        self.old()
        self.local(AF_OTHER_START="", AF_OTHER_STOP="if then", AF_OTHER_HEALTH="http://127.0.0.1:1/health")
        self.refused("AF_OTHER_START is not set", "AF_OTHER_STOP is no valid command", "both models have to use the same port")
        self.local(AF_OTHER_HOLD="sudo -n systemctl stop x")
        write(f"{lab.dir}/bin/sudo", "#!/bin/sh\n[ \"$*\" = '-n -l' ] || exit 1\necho '    (root) NOPASSWD: /usr/local/bin/spark-model'\n")
        os.chmod(f"{lab.dir}/bin/sudo", 0o755)
        self.refused("systemctl asks for a password")
        self.local(AF_OTHER_HOLD="sudo -n spark-model hold; sudo /opt/spark-model x", AF_OTHER_MODEL_ID="Another")
        self.refused("serves Other-Model-1, which is neither")
        self.local(AF_OTHER_HOLD="sudo -n spark-model hold")
        self.assertIn("spark-model works without a password", self.swap("mistral", "--dry-run"))
        self.local(AF_OTHER_IMAGES="other:1 other-vision:7")
        self.refused("rank 1         has no image other-vision:7")
        self.local(AF_OTHER_MODEL_ID="Another")
        self.refused("serves Other-Model-1, which is neither")
        self.local()
        self.refused("unknown model deepsek", args=("deepsek",))
        write(f"{lab.dir}/bin/systemctl", '#!/bin/sh\n[ "$*" != "--user is-enabled arcflash-m5" ] || echo enabled\n')
        os.chmod(f"{lab.dir}/bin/systemctl", 0o755)
        self.refused("both models would start at boot")
        os.unlink(f"{lab.dir}/bin/systemctl")
        shutil.rmtree(f"{lab.state}/node1/home/.cache/arcflash-m5")
        self.refused("rank 1 has no copy of the engine or the image yet")
        lab.flag("ssh_down")
        self.refused("rank 1 does not answer without the agent")

    def test_requests_in_flight(self):
        self.old()
        self.lab.flag("other_busy", "3")
        self.refused("requests in flight: 3", "3 request(s) are still in flight after 1 s", args=("mistral", "--drain", "1"))
        p = self.begin("mistral", "--drain", "30")
        time.sleep(4)
        self.assertEqual((p.poll(), self.boxes()), (None, self.OLD))
        self.lab.flag("other_busy", "0")
        self.assertEqual(p.wait(240), SWAPPED, self.log())
        self.lab.flag("http_busy", "2")
        self.assertIn("2 request(s) are still in flight", self.swap("other", "--drain", "0", expect=REFUSED))
        self.assertEqual(self.boxes(), self.NEW)
        self.assertIn("requests in flight are cut off: 2", self.swap("other", "--drain", "0", "--force"))
        self.assertEqual(self.boxes(), self.OLD)

    def test_pauses_of_a_benchmark(self):
        self.old()
        self.local(AF_SWAP_QUIET="4")
        self.lab.flag("other_busy", "benchmark")
        self.refused("looking for 4 s whether that lasts", "still in flight after 5 s", args=("mistral", "--drain", "5"))
        self.lab.flag("other_busy", "short")
        self.refused("looking for 4 s whether that lasts", "requests in flight: 1", "1 request(s) are still in flight after 5 s", args=("mistral", "--drain", "5"))
        self.lab.flag("other_busy", "served")
        self.assertIn("no request was in flight for 4 s", self.swap("mistral"))

    def test_model_is_needed(self):
        self.old()
        self.local(AF_OTHER_BUSY='pgrep -fa "[r]eceipt-bench-4711|receipt-bench-4712"')
        self.assertNotIn("is needed now", self.swap("mistral", "--dry-run"), "the command must not find itself")
        p = subprocess.Popen(["bash", "-c", "exec -a receipt-bench-4711 sleep 200"])
        self.addCleanup(p.kill)
        self.until(lambda: subprocess.run(["pgrep", "-f", "receipt-bench-4711"], stdout=subprocess.DEVNULL).returncode == 0)
        for args in ((), ("--force",)):
            self.refused("AF_OTHER_BUSY says that oldmodel is needed now", "receipt-bench-4711", args=("mistral", *args))
        self.local(AF_OTHER_BUSY="no-such-command")
        self.refused("AF_OTHER_BUSY ended with code 127")
        self.local(AF_OTHER_BUSY=f"test -e {self.lab.state}/late")          # begins while the swap waits for a request
        self.lab.flag("other_busy", "1")
        q = self.begin("mistral")
        time.sleep(4)
        self.lab.flag("late")
        self.lab.flag("other_busy", "0")
        self.assertEqual((q.wait(240), self.boxes()), (REFUSED, self.OLD))
        self.assertIn("WARN", self.swap("mistral", "--ignore-busy"))
        self.assertEqual(self.boxes(), self.NEW)

    def test_two_callers(self):
        self.old()
        p = self.begin("mistral")
        self.until(lambda: self.record() == "running")
        self.assertIn("another swap, start or stop is running", self.swap("other", expect=REFUSED))
        self.assertEqual(self.lab.start("sprint", env=self.ENV), 3, self.lab.out)
        self.lab.run("arcflash/swap.sh", "status", env=self.ENV)
        self.assertRegex(self.lab.out, "last swap   oldmodel to mistral, .*: running, ")
        self.assertEqual(p.wait(240), SWAPPED, self.log())
        self.assertEqual(self.boxes(), self.NEW)

    # --- back to the old model --------------------------------------------------------------------------------------------
    def restored(self, *want):
        out = self.swap("mistral", expect=RESTORED)
        for w in want:
            self.assertIn(w, out)
        self.assertIn("oldmodel serves again", out)
        self.assertEqual((self.boxes(), self.record()), (self.OLD, "restored"), out)
        self.assertFalse(os.path.exists(f"{self.lab.state}/hold"))
        out = self.swap("status")
        self.assertIn("failed, the old model was brought back", out)
        self.assertNotIn("NO MODEL SERVES", out)

    def test_new_model_does_not_start(self):
        self.old()
        self.lab.flag("fault", "exit0")
        self.restored("start-arcflash.sh ended with code 6")

    def test_old_model_needs_its_image_part(self):
        self.old()
        self.swap("mistral")
        self.lab.flag("other_vision", "loading")
        self.local(AF_OTHER_TIMEOUT="30")
        self.assertIn("health says vision is 'loading'", self.swap("other", expect=RESTORED))
        self.assertEqual(self.boxes(), self.NEW)

    def test_new_model_gives_no_answer(self):
        self.old()
        self.lab.flag("bad_answers")
        self.restored("the smoke test failed")

    def test_new_model_fails_only_the_last_request(self):
        self.old()
        self.base += "AF_SMOKE=off\n"
        self.local()
        self.lab.flag("empty_answers")
        self.restored("mistral does not work on port", "the test request got an empty reply")

    def test_worker_is_away_for_a_moment(self):
        self.old()
        self.lab.flag("worker_dies", "12")
        self.ENV = {**self.ENV, "ARCFLASH_WORKER_WAIT": "30"}
        self.restored("oldmodel is not gone: rank 1")

    def test_worker_is_away_for_good(self):
        self.old()
        self.lab.flag("worker_dies", "0")
        out = self.swap("mistral", expect=LOST)
        self.assertIn("NO MODEL SERVES", out)
        self.assertIn("NO MODEL SERVES", self.swap("status", expect=1))

    def test_watchdog_of_the_old_model(self):
        self.old()
        self.local(AF_OTHER_HOLD="")
        self.lab.flag("other_watchdog", "3")
        write(f"{self.lab.state}/fault", "stuck")               # a load that takes long enough to be disturbed
        self.restored("AF_OTHER_HOLD is not set", "something started oldmodel during the swap (rank ")

    def test_hold_stops_the_watchdog(self):
        self.old()
        self.lab.flag("other_watchdog", "1")
        self.swap("mistral")
        self.assertEqual((self.boxes(), self.starts()), (self.NEW, 1))

    def test_failed_hold(self):
        self.old()
        self.local(AF_OTHER_HOLD="false")
        out = self.swap("mistral", expect=REFUSED)
        self.assertIn("nothing was stopped, oldmodel still serves", out)
        self.assertEqual((self.boxes(), self.record(), self.touched()), (self.OLD, "refused", []))

    def test_way_back_fails(self):
        self.old()
        self.swap("mistral")
        self.lab.flag("other_norun")
        out = self.swap("other", expect=RESTORED)
        self.assertIn("the start command of oldmodel ended with code 1", out)
        self.assertEqual(self.boxes(), self.NEW)

    def test_own_check_of_the_old_model(self):
        self.old()
        self.swap("mistral")
        self.local(AF_OTHER_CHECK=f'echo "rank 1 has no stage ab"; test -e {self.lab.state}/fine')
        out = self.swap("other")
        self.assertIn("oldmodel answers, but AF_OTHER_CHECK failed: rank 1 has no stage ab. It is left running", out)
        self.assertIn("WARN        oldmodel answers, but AF_OTHER_CHECK failed", self.swap("status"))
        self.assertEqual(self.boxes(), self.OLD)
        self.lab.flag("fine")
        self.lab.flag("fault", "exit0")
        self.restored("AF_OTHER_CHECK passed")
        self.assertNotIn("WARN", self.swap("status"))

    def test_nothing_comes_back(self):
        self.old()
        self.lab.flag("fault", "exit0")
        self.lab.flag("other_norun")
        out = self.swap("mistral", expect=LOST)
        self.assertEqual((self.boxes(), self.record()), ([[], []], "lost"))
        self.assertEqual(self.starts(), 1 + 2, "two attempts")
        for text in (out, self.swap("status", expect=1)):
            for want in ("NO MODEL SERVES", "stop-arcflash.sh --now", f"\n{self.settings['AF_OTHER_STOP']}\n{self.settings['AF_OTHER_START']}\n"):
                self.assertIn(want, text)
        os.unlink(f"{self.lab.state}/other_norun")
        self.old()
        out = self.swap("status")
        self.assertIn("a model serves now", out)
        self.assertNotIn("NO MODEL SERVES", out)

    def test_start_from_nothing(self):
        self.swap("mistral")
        self.assertEqual(self.boxes(), self.NEW)

    def test_old_model_hangs(self):
        self.old()
        with open(f"{self.lab.state}/other_pid") as f:
            os.kill(int(f.read()), signal.SIGKILL)
        self.assertIn("oldmodel runs, but does not answer", self.swap("mistral", expect=REFUSED))
        self.swap("mistral", "--force")
        self.assertEqual(self.boxes(), self.NEW)

    # --- interruptions ----------------------------------------------------------------------------------------------------
    def interrupted(self, sig, group):
        self.old()
        p = self.begin("mistral")
        self.until(lambda: "stopping oldmodel" in self.log())
        (os.killpg if group else os.kill)(p.pid, sig)
        self.assertEqual(p.wait(120), 130)
        self.assertIn("the swap goes on without this terminal", p.stdout.read())
        self.until(lambda: self.record() != "running")
        self.assertEqual((self.record(), self.boxes()), ("swapped", self.NEW), self.log())

    def test_ctrl_c(self):
        self.interrupted(signal.SIGINT, True)

    def test_lost_session(self):
        self.interrupted(signal.SIGHUP, True)

    def worker(self):
        return int(subprocess.run(["pgrep", "-f", f"{self.lab.repo}/arcflash/swap.sh --work"], stdout=subprocess.PIPE, text=True).stdout.split()[0])

    def test_the_swap_itself_is_told_to_stop(self):
        self.old()
        p = self.begin("mistral")
        self.until(lambda: "starting rank 0" in self.log())
        os.killpg(self.worker(), signal.SIGTERM)
        self.assertEqual(p.wait(240), SWAPPED, self.log())
        self.assertIn("so the swap goes on", self.log())
        self.assertEqual(self.boxes(), self.NEW)

    def test_the_swap_is_killed(self):
        self.old()
        write(f"{self.lab.state}/fault", "stuck")
        p = self.begin("mistral")
        self.until(lambda: "starting rank 0" in self.log())
        os.killpg(self.worker(), signal.SIGKILL)
        p.wait(120)
        self.assertIn(": running, starting", self.swap("status", expect=1), "the start of the new model goes on")
        subprocess.run(["pkill", "-KILL", "-f", f"{self.lab.repo}/"])
        out = self.swap("status", expect=1)
        self.assertIn("INTERRUPTED while starting", out)
        self.assertIn("NO MODEL SERVES", out)

    # --- spill folders ------------------------------------------------------------------------------------------------------
    def test_only_the_two_folders(self):
        lab = self.lab
        home = f"{lab.state}/node0/home"
        shutil.rmtree(f"{home}/.cache/tensorfold-spill")
        write(f"{home}/precious/file", "x")
        os.symlink(f"{home}/precious", f"{home}/.cache/tensorfold-spill")
        os.symlink(f"{home}/precious", f"{home}/.cache/dsv41-tensorfold-spill/link")
        write(f"{home}/.cache/other-spill/file", "x")
        self.old()
        out = self.swap("mistral")
        self.assertIn("rank 0, tensorfold-spill: left alone, it is not a plain folder", out)
        self.assertIn("rank 0, dsv41-tensorfold-spill: cleared", out)
        self.assertTrue(os.path.exists(f"{home}/precious/file") and os.path.exists(f"{home}/.cache/other-spill/file"))
        self.assertEqual(os.listdir(f"{home}/.cache/dsv41-tensorfold-spill"), [".keep"])


class Files(unittest.TestCase):
    """lib/af_weights.py files"""
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="af-files-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        Lab.weights(self.dir + "/m")
        for n in (1, 2):
            shard(f"{self.dir}/m/c-{n}.safetensors")

    def test_shards(self):
        self.assertTrue(af_weights.look(self.dir + "/m", False)[0])
        self.assertEqual(af_weights.wanted_size(f"{self.dir}/m/c-1.safetensors"), os.path.getsize(f"{self.dir}/m/c-1.safetensors"))
        with open(f"{self.dir}/m/c-1.safetensors", "wb") as f:
            f.write(b"garbage that is no header")
        self.assertRegex(af_weights.look(self.dir + "/m", False)[1], "1 of 2 shards have a wrong length")

    def test_links_into_a_cache_and_volumes(self):
        os.makedirs(self.dir + "/snapshot")
        for n in os.listdir(self.dir + "/m"):
            os.symlink(f"{self.dir}/m/{n}", f"{self.dir}/snapshot/{n}")
        self.assertTrue(af_weights.look(self.dir + "/snapshot", False)[0])
        sysfs = self.dir + "/sys"
        disk(sysfs, self.dir)
        self.assertEqual(af_weights.on_nvme(self.dir, sysfs), (True, ""))
        disk(sysfs, self.dir, "virtual/block/dm-0")
        self.assertEqual(af_weights.on_nvme(self.dir, sysfs), (False, "the disk dm-0"))
        os.makedirs(f"{sysfs}/devices/virtual/block/dm-0/slaves")
        os.symlink("../../../../pci0/nvme/nvme0/nvme0n1/nvme0n1p2", f"{sysfs}/devices/virtual/block/dm-0/slaves/nvme0n1p2")
        self.assertEqual(af_weights.on_nvme(self.dir, sysfs), (True, ""))
        self.assertFalse(af_weights.on_nvme(self.dir, self.dir)[0], "NFS and the like")


class WrongModel(unittest.TestCase):
    """The real HTTP server without a model, an engine or a socket"""
    def post(self, path, body, strict=True):
        sys.path.insert(0, os.path.join(REPO, "server"))
        try:
            from http_server import make_handler
        except ImportError as e:
            self.skipTest(str(e))
        raw = json.dumps(body).encode()
        out = io.BytesIO()

        class Wire:
            def makefile(self, mode, *_):
                return io.BytesIO(b"POST %s HTTP/1.1\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (path.encode(), len(raw)) + raw)

            def sendall(self, b):
                out.write(b)

            def setsockopt(self, *_):
                pass
        reached = []
        handler = make_handler(None, None, "loaded-model", strict_model=strict)
        for n in ("_handle_chat", "_handle_completion", "_handle_anthropic_messages"):
            setattr(handler, n, lambda h, b: (reached.append(b), h._send_json(200, {})))
        handler.log_message = lambda *a: None
        handler(Wire(), ("", 0), None)

        class Got:
            def makefile(self, *_):
                return io.BytesIO(out.getvalue())
        r = HTTPResponse(Got())
        r.begin()
        return r.status, json.loads(r.read()), bool(reached)

    def test_names(self):
        for path in ("/v1/chat/completions", "/v1/completions"):
            code, d, reached = self.post(path, {"model": "other-model"})
            self.assertEqual((code, d["error"]["code"], reached), (404, "model_not_found", False))
            self.assertIn("'loaded-model'", d["error"]["message"])
        code, d, reached = self.post("/v1/messages", {"model": "other-model"})
        self.assertEqual((code, d["type"], d["error"]["type"], reached), (404, "error", "not_found_error", False))
        for body in ({"model": "loaded-model"}, {}, {"model": None}):
            self.assertEqual(self.post("/v1/chat/completions", body)[::2], (200, True), body)
        self.assertEqual(self.post("/v1/chat/completions", {"model": "other-model"}, strict=False)[::2], (200, True), "upstream takes any name")


if __name__ == "__main__":
    unittest.main()
