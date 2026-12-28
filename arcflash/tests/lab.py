"""A fake pair of Sparks for the launcher tests: a copy of the launcher, two homes, two sysfs trees, fake tools on PATH.
Addresses are documentation addresses (RFC 5737), the worker is worker.invalid. Nothing leaves the test folder."""
import atexit
import functools
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "arcflash/lib"))
sys.dont_write_bytecode = True
import af_dist  # noqa: E402

WORKER = "tester@worker.invalid"
KNOBS = """
AF_KNOB(AF_LOG_KNOBS, BOOT, FIX, 0, 1, 0, 1, "print knobs")
AF_KNOB(AF_KV_SPLIT, BOOT, DECODE_NUM, 0, 0, 0, 2, "split pool")
AF_KNOB(AF_KV_SPLIT_DECODE, GRAPH, DECODE_NUM, 1, 1, 0, 1, "decode of the split pool")
AF_RULE("AF_KV_SPLIT=1", "AF_KV_SPLIT=1 is not supported")
AF_RULE("AF_KV_SPLIT=2 AF_MOE_M128=4", "AF_MOE_M128=4 is not part of this build")
AF_KNOB(AF_MOE_M128, GRAPH, PREFILL_NUM, 0, 0, 0, 4, "prefill change")
AF_KNOB(AF_AR_TRAIN, RUNTIME, SAME_BITS, 0, 0, 0, 16, "same bits")
AF_KNOB(AF_ORDERED_UPLOAD, RUNTIME, FIX, 0, 1, 0, 1, "a fix")
AF_KNOB(AF_MULTI_K4_ROWFIX, GRAPH, FIX, 0, 1, 0, 1, "the fix that the preset upstream keeps")
AF_KNOB(AF_OP_RING, BOOT, SAME_BITS, 0, 0, 0, 1, "set by the launcher")
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_dist(dist, content=b"engine-1", knobs=KNOBS, built="2026-12-27T00:00:00Z"):
    sha = hashlib.sha256(content).hexdigest()
    d = os.path.join(dist, sha[:12])
    os.makedirs(d, exist_ok=True)
    data = {"nemochonk_engine": content, "libnc_shm.so": b"shm", "af_knobs.def": knobs.encode(), "env_names.txt": b"NC_KV_PAGED\nNC_FITQ2_TP2_VISION_RANK1\n"}
    for n, b in data.items():
        with open(os.path.join(d, n), "wb") as f:
            f.write(b)
    files = {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}
    man = json.dumps({"schema": 1, "id": sha[:12], "engine_sha256": sha, "files": files, "built_at": built, "git": "a" * 40, "sources_sha256": "x"})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        f.write(man)
    files["manifest.json"] = hashlib.sha256(man.encode()).hexdigest()
    with open(os.path.join(d, "SHA256SUMS"), "w") as f:
        f.write("".join(f"{h}  {n}\n" for n, h in files.items()))
    return d


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


@functools.cache
def template():
    """One local copy of what the launcher needs. The source tree is often a slow shared mount."""
    top = tempfile.mkdtemp(prefix="af-template-")
    atexit.register(shutil.rmtree, top, ignore_errors=True)
    for name in ("arcflash", "scripts", "server", "include"):
        shutil.copytree(os.path.join(REPO, name), os.path.join(top, "repo", name),
                        ignore=shutil.ignore_patterns("state", "archive", "dist", "results", "local.sh", "tests", "__pycache__", ".local.sh.*"))
    for name in ("start-arcflash.sh", "stop-arcflash.sh", "Makefile"):
        shutil.copy2(os.path.join(REPO, name), os.path.join(top, "repo"))
    os.makedirs(os.path.join(top, "repo/src"))
    write(os.path.join(top, "repo/include/af_knobs.def"), KNOBS)  # the result must not depend on which knobs this tree has
    os.makedirs(os.path.join(top, "repo/tools"))
    for p in glob.glob(os.path.join(REPO, "tools/memplan*")):  # the launcher works without the planner too
        shutil.copy2(p, os.path.join(top, "repo/tools"))
    shutil.copytree(os.path.join(HERE, "fakes"), os.path.join(top, "fakes"))
    shutil.copytree(os.path.join(HERE, "fixtures"), os.path.join(top, "fixtures"))
    return top


class Lab:
    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="af-lab-")
        self.repo = os.path.join(self.dir, "repo")
        self.state = os.path.join(self.dir, "fake")
        self.fakes = os.path.join(template(), "fakes")
        shutil.copytree(os.path.join(template(), "repo"), self.repo)
        self.model = [os.path.join(self.dir, f"weights{r}") for r in (0, 1)]
        for r in (0, 1):
            self.node(r)
            self.weights(self.model[r])
        self.image("arcflash-m5-runtime:" + self.sha12(os.path.join(self.repo, "arcflash/docker/Dockerfile.runtime")), 0)
        self.engine = make_dist(os.path.join(self.repo, "arcflash/dist"))
        self.http_port = free_port()
        self.run_dir = os.path.join(self.dir, "run")
        self.local(f"AF_WORKER={WORKER}", f"AF_MODEL_DIR={self.model[0]}", f"AF_WORKER_MODEL_DIR={self.model[1]}", f"AF_PORT={self.http_port}",
                   f"AF_PYTHON={self.fakes}/python-http", f"AF_RUN_DIR={self.run_dir}", "AF_HOST=127.0.0.1", "AF_BOOT_TIMEOUT=30", "AF_STOP_WAIT=2",
                   "AF_WATCHDOG=0", "AF_MEMGUARD_GIB=2")

    @staticmethod
    def sha12(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]

    def node(self, r, product="NVIDIA DGX Spark"):
        d = os.path.join(self.state, f"node{r}")
        for s in ("home", "containers", "dev/infiniband"):
            os.makedirs(os.path.join(d, s), exist_ok=True)
        write(f"{d}/dev/infiniband/uverbs0", "")
        write(f"{d}/images.json", "{}")
        write(f"{d}/driver", "580.196.07\n")
        self.memory(r, 119.0)
        write(f"{d}/sys/class/dmi/id/product_name", product + "\n")
        for i, (dev, hca, net) in enumerate((("enp1s0f0np0", "rocep1s0f0", "192.0.2"), ("enP2p1s0f0np0", "roceP2p1s0f0", "198.51.100"))):
            ip = f"{net}.{r + 1}"
            n = f"{d}/sys/class/net/{dev}"
            os.makedirs(f"{n}/device/infiniband/{hca}", exist_ok=True)
            os.makedirs(f"{n}/device/infiniband_verbs/uverbs{i}", exist_ok=True)
            write(f"{n}/speed", "200000\n")
            write(f"{n}/mtu", "9000\n")
            write(f"{n}/operstate", "up\n")
            write(f"{n}/ipv4", f"{ip}/24\n")
            port = f"{d}/sys/class/infiniband/{hca}/ports/1"
            hexip = "%02x%02x:%02x%02x" % tuple(int(x) for x in ip.split("."))
            write(f"{port}/gids/2", f"0000:0000:0000:0000:0000:ffff:{hexip}\n")
            write(f"{port}/gid_attrs/types/2", "IB/RoCE v1\n")
            write(f"{port}/gids/3", f"0000:0000:0000:0000:0000:ffff:{hexip}\n")
            write(f"{port}/gid_attrs/types/3", "RoCE v2\n")
        write(f"{d}/sys/class/net/eth0/speed", "1000\n")
        write(f"{d}/sys/class/net/eth0/ipv4", f"203.0.113.{r + 1}/24\n")

    def memory(self, r, gib):
        write(f"{self.state}/node{r}/meminfo", f"MemTotal: {int(121.6 * 1048576)} kB\nMemFree: 1000 kB\nMemAvailable: {int(gib * 1048576)} kB\n")

    @staticmethod
    def weights(d, sidecar=True, extra=b""):
        write(f"{d}/params.json", "{}")
        write(f"{d}/tekken.json", "{}")
        write(f"{d}/consolidated.safetensors.index.json", json.dumps({"weight_map": {"a": "c-1.safetensors", "b": "c-2.safetensors"}}))
        for n in (1, 2):
            with open(f"{d}/c-{n}.safetensors", "wb") as f:
                f.write(b"w" * 100 + extra)
        if sidecar:
            write(f"{d}/nc_pca256.bin", "p")

    def image(self, name, r, digest="sha256:" + "1" * 64, layers=("a", "b")):
        p = f"{self.state}/node{r}/images.json"
        with open(p) as f:
            im = json.load(f)
        im[name] = {"Id": digest, "RootFS": {"Layers": list(layers)}}
        write(p, json.dumps(im))

    def container(self, r, name, gpu=True, label=None, running=True):
        write(f"{self.state}/node{r}/containers/{name}.json", json.dumps({
            "Name": "/" + name, "State": {"Running": running, "Status": "running" if running else "exited", "ExitCode": 0, "OOMKilled": False},
            "HostConfig": {"DeviceRequests": [{"Count": -1}] if gpu else None, "Runtime": "runc"},
            "Config": {"Labels": {"arcflash.engine": label} if label else {}, "Env": []}, "Args": []}))
        write(f"{self.state}/node{r}/containers/{name}.log", "old log\n")

    def containers(self, r):
        d = f"{self.state}/node{r}/containers"
        out = {}
        for n in os.listdir(d):
            if n.endswith(".json"):
                with open(os.path.join(d, n)) as f:
                    out[n[:-5]] = json.load(f)
        return out

    def flag(self, name, text=""):
        write(os.path.join(self.state, name), text)

    def local(self, *lines):
        write(os.path.join(self.repo, "arcflash/local.sh"), "\n".join(lines) + "\n")

    def env(self, **extra):
        node = f"{self.state}/node0"
        return {"PATH": f"{self.dir}/bin:{self.fakes}:/usr/local/bin:/usr/bin:/bin", "HOME": f"{node}/home", "FAKE_STATE": self.state, "FAKE_NODE": "0",
                "ARCFLASH_SYSFS": f"{node}/sys", "ARCFLASH_MEMINFO": f"{node}/meminfo", "ARCFLASH_ZONEINFO": "/dev/null", "ARCFLASH_DEV": f"{node}/dev",
                "ARCFLASH_POLL": "0.2", "ARCFLASH_MEM_WAIT": "1", "ARCFLASH_HTTP_WAIT": "10", "LC_ALL": "C.UTF-8", "TMPDIR": self.dir, **extra}

    def run(self, script, *args, env=None, timeout=300):
        p = subprocess.run(["bash", os.path.join(self.repo, script), *args], env=self.env(**(env or {})), cwd=self.dir, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        self.out = p.stdout
        return p.returncode

    def start(self, *args, **kw):
        return self.run("start-arcflash.sh", *args, **kw)

    def stop(self, *args, **kw):
        return self.run("stop-arcflash.sh", *args, **kw)

    def calls(self):
        """[(node, argv)] of every fake docker and ssh call so far"""
        try:
            with open(os.path.join(self.state, "calls"), "rb") as f:
                recs = f.read().split(b"\n\0\n")[:-1]
        except OSError:
            return []
        return [(int(a[0]), [x.decode() for x in a[1:]]) for a in (r.split(b"\0") for r in recs)]

    def runs(self):
        return [(n, a) for n, a in self.calls() if a[:3] == ["docker", "run", "-d"]]

    def forget(self):
        for n in ("calls", "targets"):
            if os.path.exists(os.path.join(self.state, n)):
                os.unlink(os.path.join(self.state, n))

    def close(self):
        self.flag("closing")
        for r in (0, 1):
            for c in self.containers(r).values():
                if c.get("Pid"):
                    try:
                        os.kill(c["Pid"], 9)
                    except OSError:
                        pass
        if os.path.exists(f"{self.state}/http"):
            with open(f"{self.state}/http") as f:
                pid = json.load(f)["pid"]
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    if self.dir.encode() in f.read() and int(pid) != os.getpid():
                        os.kill(int(pid), 9)
            except OSError:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)       # only ever the folder made by mkdtemp above
