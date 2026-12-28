"""start-arcflash.sh and stop-arcflash.sh against a fake pair. The scripts under test are the real ones, only the tools on PATH are fake."""
import json
import os
import re
import shlex
import shutil
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import KNOBS, WORKER, Lab, make_dist, write  # noqa: E402


@unittest.skipUnless(sys.platform == "linux" and shutil.which("flock"), "runs in the dev container")
class Launcher(unittest.TestCase):
    def setUp(self):
        self.lab = Lab()
        self.addCleanup(self.lab.close)

    def ok(self, rc, want=0):
        self.assertEqual(rc, want, self.lab.out)

    def shown(self):
        """The commands a dry run prints, as argument lists."""
        out = {}
        for key, head in (("r1", "[rank 1 on"), ("r0", "[rank 0 on"), ("http", "[http on")):
            i = self.lab.out.index(head)
            out[key] = shlex.split(self.lab.out[i:].splitlines()[1])
        return out

    # --- start, dry run, stop -----------------------------------------------------------------------------------------
    def test_start_then_stop(self):
        lab = self.lab
        self.ok(lab.start("--dry-run"))
        self.assertEqual(lab.runs(), [], "a dry run must not start anything")
        self.assertEqual(os.listdir(f"{lab.state}/node1/home"), [], "a dry run must not write on the worker")
        self.assertFalse(os.path.exists(f"{lab.repo}/arcflash/state/pair.txt"))
        planner = os.path.exists(f"{lab.repo}/tools/memplan.py")
        self.assertIn("source: " + ("memplan" if planner else "built-in estimate"), lab.out)
        want = self.shown()
        self.assertIn("--strict-model", want["http"])
        self.ok(lab.start())
        self.assertIn("up: turbo, 4194304 tokens, 8 slots", lab.out)
        self.assertIn("knobs that can change tokens: AF_KV_SPLIT=2 (DECODE_NUM)\n", lab.out)
        runs = lab.runs()
        self.assertEqual([n for n, _ in runs], [1, 0], "rank 1 starts first")
        self.assertEqual(runs[0][1], want["r1"], "the live command of rank 1 differs from the dry run")
        self.assertEqual(runs[1][1], want["r0"], "the live command of rank 0 differs from the dry run")
        with open(f"{lab.state}/http") as f:
            http = json.load(f)
        self.assertEqual([f"{lab.fakes}/python-http"] + http["argv"], want["http"])
        self.assertTrue(http["lib"], "the server must find libnc_shm.so of the engine that runs")
        with open(f"{lab.repo}/arcflash/state/boot.json") as f:
            boot = json.load(f)
        self.assertEqual((boot["smoke"], boot["facts"]["state"], boot["rank0"]), ("passed", "ready", want["r0"]))
        # rank 1 got the engine and the image
        eid = os.path.basename(lab.engine)
        self.assertTrue(os.path.exists(f"{lab.state}/node1/home/.cache/arcflash-m5/engines/{eid}/nemochonk_engine"))
        # both guards run
        for r, p in ((0, f"{lab.repo}/arcflash/state/memguard.pid"), (1, f"{lab.state}/node1/home/.cache/arcflash-m5/memguard.pid")):
            with open(p) as f:
                self.assertTrue(os.path.exists(f"/proc/{f.read().strip()}"), f"guard of rank {r}")
        self.ok(lab.run("arcflash/status.sh"))
        self.assertIn("preset turbo", lab.out)
        # the picture buffer of an engine that a signal ended: ours goes, the one of another socket stays
        shm = f"{lab.state}/node0/dev/shm"
        os.makedirs(shm, exist_ok=True)
        h = 14695981039346656037
        for b in f"{lab.run_dir}/engine.sock".encode():
            h = (h ^ b) * 1099511628211 % 2**64
        for n in (f"nc_imgring_{h % 2**32:08x}", "nc_imgring_0badcafe"):
            open(f"{shm}/{n}", "w").close()
        self.ok(lab.stop())
        self.assertEqual(os.listdir(shm), ["nc_imgring_0badcafe"])
        self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}))
        self.assertFalse(os.path.exists(f"{lab.repo}/arcflash/state/pair.txt"))
        self.assertFalse(os.path.exists(f"{lab.repo}/arcflash/state/memguard.pid"))
        self.assertFalse(os.path.exists(f"{lab.state}/node1/home/.cache/arcflash-m5/memguard.pid"))
        self.assertEqual(set(open(f"{lab.state}/targets").read().split()), {WORKER}, "only the worker of this pair may be contacted")

    def test_second_start_replaces_the_pair_and_ships_nothing(self):
        lab = self.lab
        self.ok(lab.start("sprint"))
        self.assertIn("knobs that can change tokens: none is on\n", lab.out)
        lab.forget()
        self.ok(lab.start("sprint", "AF_SLOTS=4"))
        self.assertIn("rank 1 has the same build", lab.out)
        self.assertFalse([a for _, a in lab.calls() if a[:2] in (["docker", "save"], ["docker", "load"])])
        self.assertTrue([d for d in os.listdir(f"{lab.repo}/arcflash/archive") if d.startswith("run-")])
        self.assertEqual(lab.runs()[1][1][lab.runs()[1][1].index("--slots") + 1], "4")

    def test_stop_uses_the_recorded_worker(self):
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        lab.forget()
        text = open(f"{lab.repo}/arcflash/local.sh").read().replace(WORKER, "other@elsewhere.invalid")
        write(f"{lab.repo}/arcflash/local.sh", text)
        self.ok(lab.stop("--now"))
        self.assertEqual(set(open(f"{lab.state}/targets").read().split()), {WORKER})
        self.assertEqual(lab.containers(1), {})

    def test_stop_with_dead_worker_is_reported(self):
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        lab.flag("ssh_down")
        self.ok(lab.stop("--now"), 5)
        self.assertIn("more than 100 GiB", lab.out)
        self.assertEqual(lab.containers(0), {}, "rank 0 is stopped anyway")
        self.assertTrue(os.path.exists(f"{lab.repo}/arcflash/state/pair.txt"), "the record stays for the next try")
        os.unlink(f"{lab.state}/ssh_down")
        self.ok(lab.stop("--now"))
        self.assertEqual(lab.containers(1), {})

    def test_stop_leaves_foreign_container_with_our_name(self):
        lab = self.lab
        lab.container(0, "arcflash-m5", label=None)
        self.ok(lab.stop(), 5)
        self.assertIn("arcflash-m5", lab.containers(0))

    def test_stop_when_docker_does_not_answer(self):
        """No answer from Docker is not the same as no container: the engine may still hold the memory of that node."""
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        for r in (1, 0):
            lab.flag(f"node{r}/docker_down")
            self.ok(lab.stop("--now"), 5)
            self.assertIn("Docker does not answer", lab.out)
            self.assertTrue(os.path.exists(f"{lab.repo}/arcflash/state/pair.txt"), "the record stays for the next try")
            os.unlink(f"{lab.state}/node{r}/docker_down")
        self.ok(lab.stop("--now"))
        self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}))

    def test_stop_waits_as_long_as_docker_may_take(self):
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        lab.flag("node1/slow_stop", "7")
        self.ok(lab.stop("--now", env={"AF_SSH_TIMEOUT": "5", "AF_STOP_WAIT": "8"}))
        self.assertEqual(lab.containers(1), {})

    def test_stop_with_a_broken_local_sh(self):
        lab = self.lab
        local = f"{lab.repo}/arcflash/local.sh"
        good = open(local).read()
        for text, want in (("if then\n", "Going on without it"), (good + "AF_STOP_WAIT=soon\nAF_SSH_TIMEOUT=\nAF_SLOTS=99\n", "stopped"), (good + "exit 1\n", "Going on without it")):
            write(local, good)
            self.ok(lab.start("--no-smoke"))
            write(local, text)
            self.ok(lab.run("arcflash/status.sh"))
            self.ok(lab.start("--check"), 2)
            self.assertTrue(lab.containers(0)["arcflash-m5"]["State"]["Running"], "a start refuses such a file and touches nothing")
            self.ok(lab.stop("--now"))
            self.assertIn(want, lab.out)
            self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}))

    def test_stop_finds_the_http_server_without_its_pid_file(self):
        import subprocess
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        with open(f"{lab.state}/http") as f:
            pid = json.load(f)["pid"]
        # The server of another pair, and a process that has the number in our file by now
        other = subprocess.Popen(["bash", "-c", "exec -a 'python3 http_server.py --socket /elsewhere/engine.sock' sleep 60"])
        self.addCleanup(other.kill)
        write(f"{self.lab.run_dir}/http.pid", f"{other.pid}\n")
        self.ok(lab.stop())
        self.assertFalse(os.path.exists(f"/proc/{pid}/cmdline") and b"http_server" in open(f"/proc/{pid}/cmdline", "rb").read(), "our server still runs")
        self.assertIsNone(other.poll(), "a foreign process was stopped")

    # --- checks that must keep a running pair alive -------------------------------------------------------------------
    def assert_old_pair_untouched(self, code, *args):
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        lab.forget()
        self.ok(lab.start("--no-smoke", *args[1:]) if args[0] is None else args[0](), code)
        self.assertEqual(lab.runs(), [])
        for r in (0, 1):
            self.assertTrue(lab.containers(r)["arcflash-m5"]["State"]["Running"], f"rank {r} was stopped")

    def test_bad_setting_keeps_old_pair(self):
        self.assert_old_pair_untouched(2, None, "AF_SLOTS=99")
        self.assertIn("AF_SLOTS=99 is outside [1, 32]", self.lab.out)

    def test_missing_rail_keeps_old_pair(self):
        lab = self.lab

        def go():
            write(f"{lab.state}/node1/sys/class/net/enP2p1s0f0np0/operstate", "down\n")
            return lab.start("--no-smoke")
        self.assert_old_pair_untouched(2, go)
        self.assertRegex(lab.out, r"FAIL +rails +rail 1: enP2p1s0f0np0 on rank 1 is down")

    def test_folder_that_cannot_be_made_keeps_old_pair(self):
        lab = self.lab
        shutil.rmtree(lab.engine)
        lab.engine = make_dist(f"{lab.repo}/arcflash/dist", knobs=KNOBS + 'AF_KNOB(AF_SESSION_DISK, BOOT, SAME_BITS, 0, 0, 0, 1, "files")\n')
        write(f"{lab.dir}/file", "no folder")
        on = ("--no-smoke", "AF_SESSION_DISK=1")
        self.assert_old_pair_untouched(2, lambda: lab.start(*on, f"AF_SESSION_HOST_DIR={lab.dir}/file/sessions"))
        self.assertIn("cannot make AF_SESSION_HOST_DIR", lab.out)
        self.ok(lab.start(*on, f"AF_RUN_DIR={lab.dir}/file/run"), 2)
        self.assertIn("cannot write to AF_RUN_DIR", lab.out)
        write(f"{lab.state}/node1/home/.cache/arcflash-m5/sessions", "a file on rank 1")
        self.ok(lab.start(*on), 2)
        self.assertIn("cannot make the session folder on rank 1", lab.out)
        self.assertEqual(lab.runs(), [])
        os.unlink(f"{lab.state}/node1/home/.cache/arcflash-m5/sessions")
        self.ok(lab.start(*on))
        self.assertTrue(all(any(a.endswith(":/sessions") for a in argv) for _, argv in lab.runs()))

    def test_no_memory_plan_keeps_old_pair(self):
        lab = self.lab
        tool = f"{lab.repo}/arcflash/lib/af_mem.py"
        good = open(tool).read()

        def go():
            write(tool, "raise SystemExit('broken')\n")
            return lab.start("--no-smoke")
        self.assert_old_pair_untouched(2, go)
        self.assertIn("made no memory plan", lab.out)
        write(tool, good)
        self.ok(lab.start("--check"))

    def test_worker_down_keeps_old_pair(self):
        lab = self.lab

        def go():
            lab.flag("ssh_down")
            return lab.start("--no-smoke")
        self.assert_old_pair_untouched(2, go)
        self.assertIn("cannot check rank 1", lab.out)

    def test_foreign_gpu_container(self):
        lab = self.lab
        lab.container(1, "other-engine")
        self.ok(lab.start(), 4)
        self.assertIn("foreign GPU container other-engine", lab.out)
        self.assertTrue(lab.containers(1)["other-engine"]["State"]["Running"])
        self.assertEqual(lab.runs(), [])
        self.assertFalse([a for _, a in lab.calls() if a[:2] in (["docker", "stop"], ["docker", "rm"], ["docker", "kill"])])
        lab.container(1, "other-engine", running=False)
        lab.container(1, "web", gpu=False)
        lab.container(1, "dashboard")
        write(f"{lab.state}/node1/sys/fs/cgroup/docker/dashboard/memory.current", f"{200 << 20}\n")
        self.ok(lab.start("--check"))
        self.assertIn("container dashboard may use the GPU", lab.out)
        write(f"{lab.state}/node1/sys/fs/cgroup/docker/dashboard/memory.current", f"{20 << 30}\n")
        self.ok(lab.start("--check"), 1)
        self.assertIn("foreign GPU container dashboard", lab.out)

    def test_occupied_port(self):
        write(f"{self.lab.state}/node0/ports", "29591\n")
        self.ok(self.lab.start("--check"), 1)
        self.assertIn("port 29591 on this machine is in use", self.lab.out)

    def test_different_drivers_and_missing_docker(self):
        lab = self.lab
        write(f"{lab.state}/node1/driver", "590.1\n")
        self.ok(lab.start("--check"), 1)
        self.assertIn("rank 0 has 580.196.07, rank 1 has 590.1", lab.out)
        lab.flag("node1/docker_down")
        self.ok(lab.start("--check"), 1)
        self.assertIn("Docker does not answer", lab.out)

    def test_jumbo_frames(self):
        self.lab.flag("no_jumbo")
        self.ok(self.lab.start("--check"), 1)
        self.assertIn("ping with 8972 bytes", self.lab.out)

    def test_not_enough_memory(self):
        lab = self.lab
        lab.memory(1, 100)
        self.ok(lab.start(), 2)
        self.assertRegex(lab.out, r"FAIL +memory +rank 1 needs .* and has 100.0")
        self.ok(lab.start("--check", "AF_MEM_CHECK=0"))
        lab.memory(1, 116)
        self.ok(lab.start("--check"))
        self.assertRegex(lab.out, r"WARN +memory +rank 1 needs .* and has 116.0")

    def test_damaged_engine_is_refused_here_and_repaired_there(self):
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        eid = os.path.basename(lab.engine)
        there = f"{lab.state}/node1/home/.cache/arcflash-m5/engines/{eid}/nemochonk_engine"
        with open(there, "ab") as f:
            f.write(b"x")
        self.ok(lab.start("--no-smoke"))
        self.assertEqual(open(there, "rb").read(), b"engine-1")
        with open(f"{lab.engine}/nemochonk_engine", "ab") as f:
            f.write(b"x")
        self.ok(lab.start("--check"), 1)
        self.assertIn("does not match its recorded sha256", lab.out)

    def test_image_missing_or_different(self):
        lab = self.lab
        name = "arcflash-m5-runtime:" + lab.sha12(f"{lab.repo}/arcflash/docker/Dockerfile.runtime")
        lab.image(name, 1, "sha256:" + "2" * 64, ("a", "b"))
        self.ok(lab.start("--check"))
        self.assertIn("is equal on both nodes", lab.out)          # other id, same layers
        lab.image(name, 1, "sha256:" + "3" * 64, ("c",))
        self.ok(lab.start("--check"))
        self.assertIn("the start sends it", lab.out)
        write(f"{lab.state}/node0/images.json", "{}")
        self.ok(lab.start("--check"), 1)
        self.assertIn("arcflash/build.sh --image", lab.out)

    # --- weights ------------------------------------------------------------------------------------------------------
    def test_weights_over_nfs_when_the_worker_has_none(self):
        lab = self.lab
        shutil.rmtree(lab.model[1])
        self.ok(lab.start("--dry-run"))
        self.assertIn("reads the weights from rank 0 over NFS (port 2053)", lab.out)
        self.assertIn("arcflash-m5-model:/model:ro", self.shown()["r1"])
        self.ok(lab.start("--dry-run", "AF_WORKER_WEIGHTS=local"), 1)
        self.assertIn("is missing or differs from rank 0", lab.out)

    def test_incomplete_checkpoint(self):
        os.unlink(f"{self.lab.model[0]}/c-2.safetensors")
        self.ok(self.lab.start("--check"), 1)
        self.assertIn("1 of 2 shards missing", self.lab.out)

    def test_verify_weights(self):
        lab = self.lab
        self.ok(lab.start("--check", "--verify-weights"))
        self.assertIn("same sha256 on both nodes", lab.out)
        write(f"{lab.model[1]}/c-1.safetensors", "v" * 100)       # same size, other content
        self.ok(lab.start("--check", "--verify-weights"), 1)
        self.assertIn("hashes differ: c-1.safetensors", lab.out)

    def test_no_sidecar(self):
        lab = self.lab
        os.unlink(f"{lab.model[0]}/nc_pca256.bin")
        self.ok(lab.start("--dry-run"))
        self.assertNotIn("--pca-sidecar", self.shown()["r0"])
        self.ok(lab.start("--dry-run", "AF_PCA_SIDECAR=mine.safetensors"), 1)

    # --- failing boots ------------------------------------------------------------------------------------------------
    def assert_failed_boot(self, fault, code, text, *args):
        lab = self.lab
        lab.flag("fault", fault)
        self.ok(lab.start(*args), code)
        self.assertIn(text, lab.out)
        self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}), "nothing may be left behind")
        self.assertTrue([d for d in os.listdir(f"{lab.repo}/arcflash/archive") if d.startswith("failed-")])
        self.assertFalse(os.path.exists(f"{lab.repo}/arcflash/state/memguard.pid"))

    def test_nccl_fallback_is_fatal(self):
        self.assert_failed_boot("nccl", 6, "RDMA is off")

    def test_rank1_exits(self):
        self.assert_failed_boot("exit1", 6, "rank 1 ended during the start")

    def test_rank0_does_not_start(self):
        self.assert_failed_boot("norun0", 6, "rank 0 did not start")

    def test_boot_timeout_saves_a_capture(self):
        self.assert_failed_boot("stuck", 6, "not ready after 30 s", "AF_BOOT_TIMEOUT=30")
        self.assertTrue([d for d in os.listdir(f"{self.lab.repo}/arcflash/archive") if d.startswith("hang-")])

    def test_http_failure(self):
        self.lab.flag("http_dies")
        self.assert_failed_boot("", 7, "cannot load the tokenizer")

    def test_smoke_failure(self):
        lab = self.lab
        lab.flag("bad_answers")
        self.ok(lab.start(), 8)
        self.assertRegex(lab.out, r"FAIL +needle")
        self.assertTrue(lab.containers(0)["arcflash-m5"]["State"]["Running"], "AF_SMOKE=warn keeps the pair up")
        self.ok(lab.start("AF_SMOKE=stop"), 8)
        self.assertEqual(lab.containers(0), {})

    def test_smoke_answers_are_kept_per_class(self):
        """Settings that can change tokens have their own reference, the others share one."""
        lab, refs = self.lab, f"{self.lab.repo}/arcflash/state/smoke-answers.json"
        for args, n in ((["sprint"], 1), (["sprint", "AF_AR_TRAIN=1"], 1), (["sprint", "AF_MOE_M128=2"], 2), (["sprint", "AF_MOE_M128=3"], 3), (["sprint", "AF_CHUNK=8192"], 4)):
            self.ok(lab.start(*args))
            with open(refs) as f:
                got = json.load(f)
            self.assertEqual(len(got), n, (args, got))
            self.assertTrue(all(re.fullmatch(r"sprint-[0-9a-f]{8}", k) for k in got), got)
            self.assertNotRegex(lab.out, r"WARN +text")
        write(refs, "[1, 2")
        self.ok(lab.start("sprint"))
        self.assertIn("stored as the reference", lab.out)

    def test_missing_server_packages(self):
        self.lab.flag("no_packages")
        self.ok(self.lab.start("--check"), 1)
        self.assertIn("No module named 'mistral_common'", self.lab.out)

    def test_tokenizer_package_too_old_for_the_model(self):
        """The server would not start, or with NC_ALLOW_FALLBACK_TOKENIZER=1 go on with a replacement and other prompts"""
        self.lab.flag("old_tokenizer")
        self.ok(self.lab.start(), 2)
        self.assertRegex(self.lab.out, r"FAIL +http.*cannot read .*tekken.json: .*Unknown version: v15")
        self.assertEqual(self.lab.runs(), [])
        self.ok(self.lab.start("NC_ALLOW_FALLBACK_TOKENIZER=1"))
        self.assertRegex(self.lab.out, r"WARN +http.*Unknown version: v15.*gives worse answers")
        with open(f"{self.lab.state}/http") as f:
            self.assertEqual(json.load(f)["fallback"], "1")

    def test_check_of_the_tokenizer(self):
        lab = self.lab
        self.ok(lab.start("--check"))
        self.assertRegex(lab.out, r"PASS +http.*writes this model's prompts, with tools and reasoning")
        self.ok(lab.start("--offline"))
        self.assertRegex(lab.out, r"SKIP +http +offline, the server's packages and the tokenizer are not tried")
        lab.flag("no_effort")
        self.ok(lab.start("--check"), 1)
        self.assertRegex(lab.out, r"FAIL +http.*leaves out the reasoning effort of a chat")
        os.unlink(f"{lab.state}/no_effort")
        lab.flag("no_cv2")
        self.ok(lab.start("--check"))
        self.assertRegex(lab.out, r"WARN +http.*every request with a picture will fail: ModuleNotFoundError: No module named 'cv2'")
        # A slow disk says nothing about the packages, and the pair starts
        lab.flag("slow_tokenizer", "60")
        self.ok(lab.start("--no-smoke", env={"ARCFLASH_TOKENIZER_WAIT": "2"}))
        self.assertRegex(lab.out, r"WARN +http +the check of the tokenizer was not done after 2 s, so nothing is known about it")
        self.assertTrue(os.path.exists(f"{lab.state}/http"))
        lab.flag("python_dies")
        self.ok(lab.start("--check"), 1)
        self.assertRegex(lab.out, r"FAIL +http .*ended with code 139 in the check of the server's packages: Segmentation fault")

    def test_reasoning_of_earlier_turns(self):
        """Kept, except where the start stands for upstream or the owner says so. What the start decides by itself is printed"""
        said, cmd = "neutral mode sets NC_DROP_OLD_REASONING=1 for the HTTP server", "\nNC_DROP_OLD_REASONING=1 "
        for args, want in (([], None), (["AF_PROFILE=upstream"], "1"), (["AF_PROFILE=upstream", "NC_DROP_OLD_REASONING=0"], "0"), (["NC_DROP_OLD_REASONING=1"], "1")):
            self.ok(self.lab.start(*args))
            with open(f"{self.lab.state}/http") as f:
                self.assertEqual(json.load(f)["drop"], want, args)
            implied = args == ["AF_PROFILE=upstream"]
            self.assertEqual(said in self.lab.out, implied, args)
            self.ok(self.lab.start("--dry-run", *args))
            self.assertEqual((said in self.lab.out, cmd in self.lab.out), (implied, implied), args)
        self.ok(self.lab.start("--check", "NC_DROP_OLD_REASONING=yes"))
        self.assertIn("NC_DROP_OLD_REASONING='yes' does nothing, only 1 turns it on", self.lab.out)

    def begin(self, *args, **kw):
        """A start in the background, in its own session as under a terminal"""
        import subprocess
        p = subprocess.Popen(["bash", f"{self.lab.repo}/start-arcflash.sh", *args], env=self.lab.env(), cwd=self.lab.dir, stdin=subprocess.DEVNULL,
                             stderr=subprocess.STDOUT, start_new_session=True, **{"stdout": subprocess.DEVNULL, **kw})
        self.addCleanup(lambda: p.poll() is None and p.kill())
        end = time.time() + 180
        while len(self.lab.runs()) < 2:
            self.assertLess(time.time(), end)
            time.sleep(0.1)
        time.sleep(1)
        return p

    def test_interrupted_start_leaves_nothing(self):
        """Ctrl-C, a lost terminal, and Ctrl-C with "| tee", where the reader of our output is gone at that moment. Each of them twice."""
        import signal
        import subprocess
        lab = self.lab
        lab.flag("fault", "stuck")
        for r in (0, 1):
            lab.flag(f"node{r}/slow_stop", "2")
        for sig, tee in ((signal.SIGINT, False), (signal.SIGHUP, False), (signal.SIGINT, True)):
            lab.forget()
            p = self.begin("--no-smoke", "AF_BOOT_TIMEOUT=80", **({"stdout": subprocess.PIPE} if tee else {}))
            if tee:
                p.stdout.close()
            os.killpg(p.pid, sig)                       # like a terminal, to the children too
            time.sleep(1.5)
            self.assertIsNone(p.poll())
            os.killpg(p.pid, sig)                       # impatient, while the first rank is being stopped
            self.assertEqual(p.wait(240), 130, (sig, tee))
            self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}), (sig, tee))
            self.assertFalse(os.path.exists(f"{lab.repo}/arcflash/state/memguard.pid"))

    def test_interrupted_stop_is_a_whole_stop(self):
        """Ctrl-C or a lost terminal while an engine drains ends the waiting. It may refuse new requests by then, so the pair cannot simply be left alone."""
        import signal
        import subprocess
        lab = self.lab

        def go(script, *args):
            p = subprocess.Popen(["bash", f"{lab.repo}/{script}", *args], env=lab.env(AF_DRAIN_SEC="300"), cwd=lab.dir, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, start_new_session=True, text=True)
            self.addCleanup(lambda: p.poll() is None and p.kill())
            return p

        def until(p, text):
            seen = ""
            for line in p.stdout:
                seen += line
                if text in line:
                    return
            self.fail(seen)

        def stopping(r):
            end = time.time() + 180
            while not [1 for n, a in lab.calls() if n == r and a[:2] == ["docker", "stop"]]:
                self.assertLess(time.time(), end)
                time.sleep(0.05)

        for r in (0, 1):
            lab.flag(f"node{r}/slow_stop", "2")
        busy = json.dumps({"status": "ok", "active_sessions": 1})
        self.ok(lab.start("--no-smoke"))
        for sig, script, args, code, want in ((signal.SIGINT, "stop-arcflash.sh", (), 0, "stopped"),
                                              (signal.SIGHUP, "start-arcflash.sh", ("--no-smoke",), 130, "The old pair is down and nothing was started")):
            lab.flag("health.json", busy)
            lab.forget()
            p = go(script, *args)
            until(p, "active session(s)")
            os.killpg(p.pid, sig)
            for r in (0, 1):                                    # and again while each of the ranks is being stopped
                stopping(r)
                os.killpg(p.pid, sig)
            out, _ = p.communicate(timeout=240)
            self.assertEqual(p.returncode, code, out)
            self.assertIn("the stop goes on", out)
            self.assertIn(want, out)
            self.assertNotIn("Traceback", out)
            self.assertEqual((lab.containers(0), lab.containers(1), lab.runs()), ({}, {}, []), out)
            os.unlink(f"{lab.state}/health.json")
            self.ok(lab.start("--no-smoke"))

    # --- remote protection --------------------------------------------------------------------------------------------
    def test_no_ssh_from_a_machine_that_is_no_spark(self):
        lab = self.lab
        write(f"{lab.state}/node0/sys/class/dmi/id/product_name", "Some Laptop\n")
        os.makedirs(f"{lab.dir}/bin")
        write(f"{lab.dir}/bin/nvidia-smi", "#!/bin/sh\nexit 9\n")
        os.chmod(f"{lab.dir}/bin/nvidia-smi", 0o755)
        for args in ([], ["--check"], ["--dry-run"]):
            self.assertNotEqual(lab.start(*args), 0)
            self.assertIn("not a DGX Spark", lab.out)
        for script in ("arcflash/status.sh", "arcflash/hang-capture.sh", "arcflash/fleet-doctor.py"):
            if script.endswith(".sh"):
                lab.run(script)
        lab.stop()
        self.assertEqual([a for _, a in lab.calls() if a[0] == "ssh"], [], "ssh was called")
        lab.start("--check", env={"AF_ALLOW_REMOTE": "1"})
        self.assertTrue([a for _, a in lab.calls() if a[0] == "ssh"])

    def test_offline_contacts_nothing(self):
        lab = self.lab
        write(f"{lab.dir}/links", "0 link a0 h0 192.0.2.1/24 3 9000 200000 up\n0 link a1 h1 198.51.100.1/24 3 9000 200000 up\n"
              "1 link b1 g1 198.51.100.2/24 3 9000 200000 up\n1 link b0 g0 192.0.2.2/24 3 9000 200000 up\n")
        self.ok(lab.start("--offline", f"AF_LINKS_FILE={lab.dir}/links"))
        self.assertEqual(lab.calls(), [])
        self.assertIn("NCCL_IB_HCA=g0,g1", self.shown()["r1"])
        self.assertIn("NC_TP_MASTER=192.0.2.1", self.shown()["r1"])
        self.ok(lab.start("--offline"))
        self.assertIn("NCCL_IB_HCA=<RANK1_HCAS>", self.shown()["r1"])
        self.assertEqual(lab.calls(), [])

    def test_dry_run_with_unreachable_worker_uses_placeholders(self):
        lab = self.lab
        lab.flag("ssh_down")
        self.ok(lab.start("--dry-run"), 1)
        r1 = self.shown()["r1"]
        self.assertIn("NCCL_IB_HCA=<RANK1_HCAS>", r1)
        self.assertTrue([a for a in r1 if a.startswith("<WORKER_HOME>/.cache/arcflash-m5/engines/")])

    # --- environment and secrets --------------------------------------------------------------------------------------
    def test_environment_reaches_both_ranks_and_secrets_do_not(self):
        lab = self.lab
        text = open(f"{lab.repo}/arcflash/local.sh").read()
        write(f"{lab.repo}/arcflash/local.sh", text + "API_KEY='sk-secret value'\nNC_TEST_NOTE='two words'\nNCCL_DEBUG=\n")
        self.ok(lab.start("--dry-run", "AF_AR_TRAIN=1", "AF_MODEL_CHECK=0", env={"NC_SOME_TOKEN": "hidden"}))
        self.assertNotIn("--strict-model", lab.out)
        self.assertNotIn("sk-secret", lab.out)
        self.assertNotIn("hidden", lab.out)
        cmds = self.shown()
        for r in ("r0", "r1"):
            for want in ("NC_TEST_NOTE=two words", "NCCL_DEBUG=", "AF_AR_TRAIN=1", "AF_KV_SPLIT=2", "NC_KV_POOL_PAGES=16384"):
                self.assertIn(want, cmds[r])
        self.assertEqual(cmds["r0"][cmds["r0"].index("--label") + 3], cmds["r1"][cmds["r1"].index("--label") + 3], "digest label")
        self.ok(lab.start())
        self.assertNotIn("sk-secret", json.dumps(lab.calls()))
        self.assertEqual(json.load(open(f"{lab.state}/http"))["key"], "sk-secret value")
        for d, _, files in os.walk(f"{lab.repo}/arcflash/state"):
            for n in files:
                self.assertNotIn(b"sk-secret", open(os.path.join(d, n), "rb").read(), n)
        self.assertFalse([d for d in os.listdir(lab.dir) if d.startswith("arcflash.")], "temporary folders are removed")

    def test_http_under_systemd(self):
        lab = self.lab
        os.makedirs(f"{lab.dir}/bin")
        write(f"{lab.dir}/bin/systemctl", "#!/bin/bash\n[[ \"$*\" == *is-system-running* ]] && echo running\n[[ \"$*\" == *'stop arcflash-m5-http'* ]] && "
              "kill \"$(cat $FAKE_STATE/unit.pid)\"\nexit 0\n")
        write(f"{lab.dir}/bin/systemd-run", """#!/bin/bash
printf '%q ' "$@" >> "$FAKE_STATE/units"; echo >> "$FAKE_STATE/units"
while [[ "$1" == --* ]]; do shift; done
setsid "$@" > /dev/null 2>&1 < /dev/null & echo $! > "$FAKE_STATE/unit.pid"
""")
        for n in ("systemctl", "systemd-run"):
            os.chmod(f"{lab.dir}/bin/{n}", 0o755)
        self.ok(lab.start(env={"API_KEY": "sk-secret"}))
        units = open(f"{lab.state}/units").read()
        self.assertIn("--unit=arcflash-m5-http --setenv=API_KEY --property", units)
        self.assertNotIn("sk-secret", units)
        self.ok(lab.stop())

    # --- lock, watchdog, switch ---------------------------------------------------------------------------------------
    def test_lock(self):
        import subprocess
        lab = self.lab
        os.makedirs(f"{lab.repo}/arcflash/state")
        p = subprocess.Popen(["flock", f"{lab.repo}/arcflash/state/lifecycle.lock", "sleep", "20"])
        time.sleep(0.5)
        self.ok(lab.start(), 3)
        self.ok(lab.stop(), 3)
        p.kill()

    def watch(self):
        import subprocess
        lab = self.lab
        return subprocess.Popen(["bash", f"{lab.repo}/arcflash/lib/watch.sh"], env=lab.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_watchdog_stops_rank0_when_rank1_dies(self):
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        w = self.watch()
        time.sleep(2)
        self.assertIsNone(w.poll())
        p = f"{lab.state}/node1/containers/arcflash-m5.json"
        c = json.load(open(p))
        c["State"].update(Running=False, Status="exited", ExitCode=0)      # not asked for, so it is a failure in spite of the code
        write(p, json.dumps(c))
        out, _ = w.communicate(timeout=240)
        self.assertEqual(w.returncode, 1, out)
        self.assertIn("rank 1 ended with code 0", out)
        self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}))
        cap = [d for d in os.listdir(f"{lab.repo}/arcflash/archive") if d.startswith("hang-")]
        self.assertTrue(cap)
        self.assertIn("rank 1:", open(f"{lab.repo}/arcflash/archive/{cap[0]}/summary.txt").read())

    def ends(self, r, code):
        """Rank r ends by itself with this code."""
        p = f"{self.lab.state}/node{r}/containers/arcflash-m5.json"
        with open(p) as f:
            c = json.load(f)
        if c.get("Pid"):
            os.kill(c["Pid"], 9)
        c["State"].update(Running=False, Status="exited", ExitCode=code)
        write(p + ".new", json.dumps(c))
        os.replace(p + ".new", p)

    def test_start_after_both_ranks_crashed(self):
        """The HTTP server outlives its engine. Its port belongs to the pair that the next start replaces."""
        lab = self.lab

        def runs(pid):          # a process that ended can stay as a zombie, then it has no command line
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    return bool(f.read())
            except OSError:
                return False
        self.ok(lab.start("--no-smoke"))
        first = json.load(open(f"{lab.state}/http"))["pid"]
        self.ends(0, 1)
        self.ends(1, 1)
        self.assertTrue(runs(first))
        write(f"{lab.state}/node0/ports", f"{lab.http_port}\n")        # what ss sees: the server still listens
        self.ok(lab.start("--no-smoke"))
        self.assertRegex(lab.out, rf"INFO +ports +the HTTP server of an earlier start still has port {lab.http_port} ")
        second = json.load(open(f"{lab.state}/http"))["pid"]
        self.assertNotEqual(second, first)
        self.assertFalse(runs(first))
        # the same crash, but now somebody else listens there
        self.ends(0, 1)
        self.ends(1, 1)
        os.kill(second, 9)
        self.ok(lab.start("--no-smoke"), 2)
        self.assertRegex(lab.out, rf"FAIL +ports +port {lab.http_port} on this machine is in use")

    def test_a_rank_that_lost_the_other_one(self):
        """Exit code 75 (AF_EXIT_PEER_LOST): both ranks are started again, and the messages say which one failed first."""
        lab = self.lab
        for codes, words in (((75, 139), ["rank 0 ended with code 75 (it lost the other rank, start both again)", "rank 1 ended with code 139 (it crashed)",
                                         "rank 1 failed first"]),
                             ((75, 75), ["each rank lost the other one, so look at the link"])):
            self.ok(lab.start("--no-smoke"))
            w = self.watch()
            time.sleep(2)
            self.assertIsNone(w.poll())
            self.ends(1, codes[1])
            self.ends(0, codes[0])
            out, _ = w.communicate(timeout=60)
            self.assertEqual(w.returncode, 1, out)          # systemd starts both again
            for x in words:
                self.assertIn(x, out)
            self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}))

        self.ok(lab.start("--no-smoke"))
        self.ends(0, 75)
        self.ok(lab.run("arcflash/status.sh"), 1)
        self.assertIn("rank 0    exited with code 75 (it lost the other rank, start both again), engine", lab.out)
        self.assertIn("rank 1    running, engine", lab.out)
        self.assertIn("./start-arcflash.sh starts both again", lab.out)
        self.ok(lab.start("--no-smoke"))
        self.assertTrue(all(lab.containers(r)["arcflash-m5"]["State"]["Running"] for r in (0, 1)))
        self.ok(lab.run("arcflash/status.sh"))
        self.assertNotIn("starts both again", lab.out)

    def test_how_the_last_stop_went(self):
        lab = self.lab
        last = f"{lab.repo}/arcflash/state/last-stop.txt"
        self.ok(lab.start("--no-smoke"))
        self.ok(lab.stop("--now"))
        self.assertNotIn("ended with code", lab.out)
        with open(last) as f:
            self.assertRegex(f.read(), r"^stop \S+\nrank0 ended 0 after \d+ s\nrank1 ended 0 after \d+ s\nboth \d+ s\n$")
        self.ok(lab.start("--no-smoke"))
        lab.flag("node1/stop_end", "143 [daemon] Not stopped after 25 s, ending the process\n[session] stopping before 3 prefixes were written\n")
        self.ok(lab.stop("--now"))
        self.assertRegex(lab.out, r"rank 1 ended with code 143 \(the stop signal ended it before it was done\), \d+ s")
        with open(last) as f:
            said = f.read()
        self.assertRegex(said, r"rank1 ended 143 after \d+ s\nrank1 \[daemon\] Not stopped after 25 s, ending the process\nrank1 \[session\] stopping before 3 pre")

    def test_watchdog_survives_a_docker_daemon_that_restarts(self):
        import signal
        import subprocess
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        w = self.watch()
        for r in (0, 1):
            find = lambda: [p for p in filter(str.isdigit, os.listdir("/proc")) if self.waits(p, r)]
            end = time.time() + 180
            while not find():
                self.assertLess(time.time(), end)
                time.sleep(0.1)
            lab.flag(f"node{r}/docker_down")
            for p in find():
                os.kill(int(p), signal.SIGKILL)
            time.sleep(1.5)
            os.unlink(f"{lab.state}/node{r}/docker_down")
            time.sleep(1)
            self.assertIsNone(w.poll(), f"rank {r}: the pair was stopped because Docker did not answer for a moment")
            self.assertTrue(lab.containers(0)["arcflash-m5"]["State"]["Running"])
        subprocess.run([f"{lab.fakes}/docker", "stop", "arcflash-m5"], env=lab.env(), check=True)
        out, _ = w.communicate(timeout=240)
        self.assertEqual(w.returncode, 1, out)
        self.assertIn("rank 0 ended with code 0", out)

    @staticmethod
    def waits(pid, r):
        """Whether this is the fake `docker wait` of a node"""
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f, open(f"/proc/{pid}/environ", "rb") as g:
                return b"/docker\0wait\0" in f.read() and f"FAKE_NODE={r}\0".encode() in g.read() + b"\0"
        except OSError:
            return False

    def test_hang_capture_compares_the_command_rings(self):
        lab = self.lab
        self.ok(lab.start("--no-smoke"))
        self.assertTrue(all("AF_OP_RING=1" in a for _, a in lab.runs()))
        self.ok(lab.run("arcflash/hang-capture.sh", f"{lab.dir}/cap"))
        self.assertIn("rank 1 is inside command 2 FORWARD_TRUNK_RANGE (a=2 b=16384 c=0) since 7.0 s", lab.out)
        self.assertNotRegex(lab.out, r"last engine line: \[af-ring\]")
        lab.flag("health.json", json.dumps({"status": "ok", "active_sessions": 0, "af_admin": 1, "ok": True, "idle": True}))
        self.ok(lab.stop())
        self.assertNotIn("still active", lab.out)
        self.ok(lab.start("--no-smoke", "AF_OP_RING=0"))
        self.ok(lab.run("arcflash/hang-capture.sh", f"{lab.dir}/cap2"))
        self.assertNotIn("commands between the ranks", lab.out)

    def test_watchdog_stall_and_requested_stop(self):
        lab = self.lab
        self.ok(lab.start("--no-smoke", "AF_STALL_SEC=10"))
        w = self.watch()
        lab.flag("health.json", json.dumps({"active_sessions": 1, "af_idle_ms": 4000}))
        time.sleep(3)
        self.assertIsNone(w.poll(), "4 s without progress is not a stall")
        lab.flag("health.json", json.dumps({"active_sessions": 1, "af_idle_ms": 11000}))
        out, _ = w.communicate(timeout=240)
        self.assertEqual(w.returncode, 1, out)
        self.assertIn("no progress for 11 s", out)
        os.unlink(f"{lab.state}/health.json")
        self.ok(lab.start("--no-smoke"))
        w = self.watch()
        time.sleep(2)
        self.ok(lab.stop("--now"))
        out, _ = w.communicate(timeout=240)
        self.assertEqual(w.returncode, 0, out)
        self.assertIn("the stop was requested", out)

    def test_supervisor(self):
        """arcflash/systemd/supervise.sh as systemd runs it, and the drill of the cluster day: rank 1 is killed."""
        import signal
        import subprocess
        lab = self.lab

        def begin(*args):
            p = subprocess.Popen(["bash", f"{lab.repo}/arcflash/systemd/supervise.sh", *args], env=lab.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.addCleanup(lambda: p.poll() is None and p.kill())
            return p

        def until(p, text):
            seen = ""
            for line in p.stdout:
                seen += line
                if text in line:
                    return
            self.fail(seen)

        p = begin("--no-smoke")
        until(p, "watching arcflash-m5")
        self.assertEqual(lab.run("arcflash/systemd/supervise.sh", "AF_SLOTS=99"), 2, lab.out)       # not tried again by systemd
        self.assertTrue(lab.containers(0)["arcflash-m5"]["State"]["Running"])
        self.assertIsNone(p.poll())
        subprocess.run([f"{lab.fakes}/ssh", "tester@worker.invalid", "docker kill arcflash-m5"], env=lab.env(), check=True, stdout=subprocess.DEVNULL)
        out, _ = p.communicate(timeout=240)
        self.assertEqual(p.returncode, 1, out)                                                      # tried again
        self.assertIn("rank 1 ended with code", out)
        self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}))
        self.assertTrue([d for d in os.listdir(f"{lab.repo}/arcflash/archive") if d.startswith("hang-")])

        p = begin("--no-smoke")
        until(p, "watching arcflash-m5")
        self.ok(lab.stop("--now"))
        out, _ = p.communicate(timeout=240)
        self.assertEqual(p.returncode, 0, out)                                                      # stays down

        lab.flag("fault", "stuck")
        lab.forget()
        p = begin("--no-smoke", "AF_BOOT_TIMEOUT=80")
        end = time.time() + 180
        while len(lab.runs()) < 2:
            self.assertLess(time.time(), end)
            time.sleep(0.1)
        time.sleep(1)
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=240)
        self.assertEqual(p.returncode, 130, out)
        self.assertEqual((lab.containers(0), lab.containers(1)), ({}, {}))

    def test_switch(self):
        lab = self.lab
        self.ok(lab.run("arcflash/switch.sh"))
        self.assertRegex(lab.out, r"\* turbo")
        local = f"{lab.repo}/arcflash/local.sh"
        before = open(local).read()
        self.ok(lab.run("arcflash/switch.sh", "sprint", "--no-restart"))
        self.assertEqual(open(local).read(), before + "AF_PROFILE=sprint\n")
        write(local, before + "AF_SLOTS=6\nAF_PROFILE=sprint # mine\n")
        self.ok(lab.run("arcflash/switch.sh", "agents"))
        self.assertIn("local.sh keeps AF_SLOTS=6 instead of 8 from preset agents", lab.out)
        self.assertIn("up: agents", lab.out)
        self.assertEqual(open(local).read(), before + "AF_SLOTS=6\nAF_PROFILE=agents\n")
        lab.flag("no_jumbo")
        lab.forget()
        self.assertNotEqual(lab.run("arcflash/switch.sh", "sprint"), 0)
        self.assertIn("AF_PROFILE=agents", open(local).read())
        self.assertTrue(lab.containers(0)["arcflash-m5"]["State"]["Running"])
        self.assertNotEqual(lab.run("arcflash/switch.sh", "nonsense"), 0)

    def test_engine_choice(self):
        lab = self.lab
        old = make_dist(f"{lab.state}/node0/home/.cache/arcflash-m5/engines", b"engine-0", built="2026-01-01T00:00:00Z")
        self.ok(lab.start("--dry-run"))
        self.assertIn(os.path.basename(lab.engine), self.shown()["r0"][self.shown()["r0"].index("-v") + 3])
        eid = os.path.basename(old)
        self.ok(lab.start("--dry-run", f"AF_ENGINE={eid[:6]}"))
        self.assertTrue([a for a in self.shown()["r0"] if a.startswith(old)])
        self.ok(lab.start("--dry-run", "AF_ENGINE=zzz"), 1)
        self.assertRegex(lab.out, r"FAIL +engine +.*AF_ENGINE=zzz: 0 builds match. Available: \w{12}, \w{12}")
        self.ok(lab.start("AF_ENGINE=zzz"), 2)
        self.assertEqual(lab.runs(), [])


if __name__ == "__main__":
    unittest.main()
