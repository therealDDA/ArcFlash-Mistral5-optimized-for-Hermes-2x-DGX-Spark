"""The launcher against the upstream files next to it: the functions the adapter borrows still exist, and the upstream preset gives the engine
exactly the arguments and variables that upstream's own two-Spark launcher prints in its dry run."""
import os
import re
import shlex
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from lab import Lab, write  # noqa: E402



def read(p):
    with open(os.path.join(REPO, p), encoding="utf-8") as f:
        return f.read()


class Drift(unittest.TestCase):
    def test_borrowed_functions(self):
        """lib/upstream.sh calls these, and they call the two ssh helpers it replaces."""
        cluster = read("scripts/tp4_cluster.sh")
        body = {m[1]: m[2] for m in re.finditer(r"^(\w+)\(\) \{\n(.*?)^\}", cluster, re.M | re.S)}
        for f in ("tp4_ensure_nfs_export", "tp4_nfs_volume", "tp4_pin_volume", "tp4_pick_probe_image", "tp4_nfs_server"):
            self.assertIn(f, body, f"{f} disappeared upstream")
        self.assertRegex(cluster, r"(?m)^wssh_n\(\) \{")
        self.assertRegex(cluster, r"(?m)^wsh_n\(\) \{")
        ours = read("arcflash/lib/upstream.sh")
        used = set()
        for f in ("tp4_ensure_nfs_export", "tp4_nfs_volume", "tp4_pin_volume", "tp4_pick_probe_image", "tp4_nfs_server"):
            used |= set(re.findall(r"\$\{([A-Z][A-Z0-9_]+)", body[f]))
        unset = {v for v in used if not re.search(rf"(?m)^\s*{v}=", ours)}
        self.assertEqual(unset, set(), "upstream reads variables that lib/upstream.sh does not set")

    def test_no_direct_ssh_in_borrowed_functions(self):
        """Direct ssh would go around the gate in lib/nodes.sh. `ssh -G` only prints the client configuration."""
        cluster = read("scripts/tp4_cluster.sh")
        for f in ("tp4_ensure_nfs_export", "tp4_nfs_volume", "tp4_pin_volume", "tp4_pick_probe_image", "tp4_nfs_server"):
            body = re.search(rf"^{f}\(\) \{{\n(.*?)^\}}", cluster, re.M | re.S)[1]
            self.assertEqual(re.findall(r"\b(?:ssh(?! -G)|scp|rsync)\s+[-$\"]", body), [], f)

    def test_our_scripts_reach_the_worker_in_one_place(self):
        for d, _, files in os.walk(os.path.join(REPO, "arcflash")):
            if "tests" in d or "state" in d or "bench" in d:
                continue
            for n in files:
                if not n.endswith((".sh", ".py")) or n in ("ship.sh",):
                    continue
                for i, line in enumerate(read(os.path.join(os.path.relpath(d, REPO), n)).splitlines(), 1):
                    code = line.split("#", 1)[0]
                    if re.search(r"(?:^|[|;&(]\s*|\btimeout\b.*\s)(?:ssh|scp|rsync)\s", code):
                        self.assertTrue(n == "nodes.sh" and '"${opts[@]}"' in code, f"{n}:{i}: {line.strip()}")


@unittest.skipUnless(sys.platform == "linux" and shutil.which("flock"), "runs in the dev container")
class Parity(unittest.TestCase):
    maxDiff = None

    def test_upstream_preset_equals_upstream_launcher(self):
        lab = Lab()
        self.addCleanup(lab.close)
        for n in ("start-flash-tp4.sh", "start-flash-fitq-tp2.sh", "stop-flash-tp4.sh"):
            shutil.copy2(os.path.join(REPO, n), lab.repo)
        shutil.copytree(os.path.join(REPO, "docker"), f"{lab.repo}/docker")
        # Upstream's probes need a few more answers than ours.
        os.makedirs(f"{lab.dir}/bin")
        write(f"{lab.dir}/bin/ip", r"""#!/bin/bash
sys="$ARCFLASH_SYSFS/class/net"
case "$*" in
  *"route show default"*) echo "default via 203.0.113.254 dev eth0" ;;
  *"route get"*) echo "$5 dev enp1s0f0np0 src 192.0.2.$((${FAKE_NODE:-0} + 1)) uid 0" ;;
  *"addr show dev"*) exec "%s/ip" "$@" ;;
  *"addr show"*) for d in "$sys"/*; do while read -r c; do echo "1: ${d##*/}    inet $c scope global ${d##*/}"; done < "$d/ipv4"; done ;;
esac
""" % lab.fakes)
        os.chmod(f"{lab.dir}/bin/ip", 0o755)
        # upstream reads /sys directly
        script = read("scripts/tp4_cluster.sh")
        with open(f"{lab.repo}/scripts/tp4_cluster.sh", "w") as f:
            f.write(re.sub(r"(?<![\w$}])/sys/class", "${ARCFLASH_SYSFS}/class", script))
        env = lab.env(DRY_RUN="1", MODEL_DIR=lab.model[0], WORKER1="tester@worker.invalid", MASTER_ADDR="192.0.2.1", MEM_CHECK="0", TERM="dumb",
                      WORKER_WEIGHTS="nfs")
        p = subprocess.run(["bash", f"{lab.repo}/start-flash-fitq-tp2.sh"], env=env, cwd=lab.repo, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout)
        theirs = {}
        for r in "01":
            i = p.stdout.index(f"[dry-run rank {r} on")
            theirs[r] = shlex.split(p.stdout[i:].splitlines()[1])
        self.assertEqual(lab.start("upstream", "--dry-run"), 0, lab.out)
        self.assertNotIn("--strict-model", lab.out)
        ours = {}
        for r, head in (("1", "[rank 1 on"), ("0", "[rank 0 on")):
            ours[r] = shlex.split(lab.out[lab.out.index(head):].splitlines()[1])

        def env_of(cmd):
            return {k: v for k, _, v in (cmd[i + 1].partition("=") for i, a in enumerate(cmd) if a == "-e")}

        def args_of(cmd):
            return cmd[cmd.index("/opt/nemochonk/bin/nemochonk_engine") + 1:]

        for r in "01":
            a, b = args_of(theirs[r]), args_of(ours[r])
            if r == "0":
                self.assertEqual((a[-2], b[-2]), ("--serve-socket",) * 2)
                a, b = a[:-2], b[:-2]
            self.assertEqual(a, b, f"engine arguments of rank {r}")
            x, y = env_of(theirs[r]), env_of(ours[r])
            # Upstream orders the adapters by device number on each node, ArcFlash by subnet. Both agree on this fixture. They differ on
            # purpose when the nodes number their ports differently (tests/test_links.py, crossed cables).
            # Three additions: the marker for neutral mode, the one correction that the preset keeps, and the prefix entry count written out
            # (16 is the engine's own default).
            self.assertEqual((y.pop("AF_NEUTRAL"), y.pop("AF_MULTI_K4_ROWFIX"), y.pop("NC_PREFIX_GLOBAL_LRU")), ("1", "1", "16"))
            self.assertEqual(x, y, f"environment of rank {r}")
            flags = lambda c: {(c[i], c[i + 1]) for i, v in enumerate(c) if v in ("--gpus", "--network", "--shm-size", "--cap-add", "--ulimit")}
            self.assertEqual(flags(theirs[r]), flags(ours[r]))
        src = read("src/engine.cu")
        self.assertRegex(src, r"global_lru_entries\s*=\s*16")


if __name__ == "__main__":
    unittest.main()
