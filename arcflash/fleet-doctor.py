#!/usr/bin/env python3
"""Compares the two Sparks and shows what a start would trip over. Reads only, one column per node.

  arcflash/fleet-doctor.py                    table and findings, exit 1 when something needs fixing
  arcflash/fleet-doctor.py --container-test   also starts a throwaway container with the GPU on both nodes (runs nvidia-smi -L)
  arcflash/fleet-doctor.py --json             the raw facts

All access to the nodes goes through lib/doctor_probe.sh, which follows the same rules as the launcher: no ssh from a machine that is not
a DGX Spark unless AF_ALLOW_REMOTE=1. Idea and table form from fleet-doctor.py of ArcFlash-DSV41 and pico-dgx-ds4, see CREDITS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [("host", "Host"), ("os", "System"), ("kernel", "Kernel"), ("uptime_days", "Uptime (days)"), ("gpu", "GPU"), ("driver", "NVIDIA driver"),
        ("docker", "Docker"), ("runtime", "GPU runtime"), ("container_test", "Container test"), ("gpu_clock", "GPU clock"),
        ("gpu_temp", "GPU temperature (C)"), ("gpu_power", "GPU power"), ("throttle", "Throttle reasons"), ("governor", "CPU governor"),
        ("mem", "Free memory (GiB)"), ("mem_total", "Memory (GiB)"), ("swap_gib", "Swap (GiB)"), ("oom_kills", "OOM kills since boot"),
        ("disk", "Free disk (GiB)"), ("verbs", "RDMA devices"), ("rails", "Rails"), ("image", "Runtime image"), ("engine", "Engine copy"),
        ("ours", "Our container"), ("foreign", "Other GPU containers"), ("gpu_process", "GPU use outside Docker"), ("weights", "Weights"),
        ("time", "Clock difference (s)")]


def parse(text: str) -> list[dict]:
    nodes: list[dict] = [{"links": [], "foreign": []}, {"links": [], "foreign": []}]
    for line in text.splitlines():
        r, _, rest = line.partition(" ")
        if r not in ("0", "1") or not rest:
            continue
        n = nodes[int(r)]
        if rest.startswith("link "):
            n["links"].append(rest.split()[1:])
        elif rest.startswith("addr "):
            continue
        elif "=" in rest:
            k, _, v = rest.partition("=")
            if k == "foreign":
                n["foreign"].append(v)
            else:
                n[k] = v.strip()
    return nodes


def judge(nodes: list[dict]) -> tuple[list[str], list[str]]:
    """(findings that stop a start, hints)"""
    bad, hint = [], []
    a, b = nodes
    for r, n in enumerate(nodes):
        if "home" not in n:
            bad.append(f"rank {r} gave no answer: {n.get('error', 'unknown reason')}")
            continue
        if n.get("docker", "no") == "no":
            bad.append(f"rank {r}: Docker does not answer for this user")
        elif n.get("runtime") != "nvidia":
            bad.append(f"rank {r}: Docker has no NVIDIA runtime")
        if not n.get("driver"):
            bad.append(f"rank {r}: nvidia-smi does not answer")
        if n.get("container_test") == "failed":
            bad.append(f"rank {r}: a container cannot use the GPU")
        if n.get("verbs", "0") == "0":
            bad.append(f"rank {r}: no RDMA device files in /dev/infiniband")
        for f in n["foreign"]:
            bad.append(f"rank {r}: GPU container {f} of another recipe is running")
        if n.get("ours", "").endswith("unlabelled"):
            bad.append(f"rank {r}: a container with our name exists that ArcFlash did not create")
        if n.get("weights_complete", "1") != "1":
            hint.append(f"rank {r}: no complete checkpoint (fine on rank 1 when it reads over NFS)")
        for dev, _, ip, gid, mtu, speed, state in (x for x in n["links"] if len(x) == 7):
            if state != "up":
                hint.append(f"rank {r}: {dev} is {state}")
            elif int(speed) < 100000:
                hint.append(f"rank {r}: {dev} runs at {speed} Mb/s")
            elif int(mtu) < 9000:
                hint.append(f"rank {r}: {dev} has MTU {mtu}, 9000 is recommended")
            if gid == "-":
                hint.append(f"rank {r}: no RoCE v2 GID for {ip}")
        try:
            if int(n.get("disk_kb") or 0) < 6 << 20:
                hint.append(f"rank {r}: less than 6 GiB of free disk in the home folder")
            if int(n.get("oom_kills") or 0) > 0:
                hint.append(f"rank {r}: the kernel killed {n['oom_kills']} process(es) for memory since boot")
            if int((n.get("throttle") or "0").strip(), 16) & ~0x1:
                hint.append(f"rank {r}: the GPU is throttled ({n['throttle'].strip()})")
        except ValueError:
            pass
        if n.get("gpu_process"):
            hint.append(f"rank {r}: process {n['gpu_process']} uses the GPU outside Docker")
    if "home" in a and "home" in b:
        for k, name in (("driver", "NVIDIA drivers"), ("kernel", "kernels")):
            if a.get(k) != b.get(k):
                (bad if k == "driver" else hint).append(f"{name} differ: {a.get(k) or 'none'} and {b.get(k) or 'none'}")
        if a.get("image") and b.get("image") and a["image"] != b["image"] and a.get("layers") != b.get("layers"):
            hint.append("the runtime image differs, the next start sends it again")
        if abs(clock(a, b)) > 30:
            hint.append(f"the clocks differ by {clock(a, b)} s")
        if a.get("weights_complete") == b.get("weights_complete") == "1" and a.get("weights_digest") != b.get("weights_digest"):
            bad.append("the checkpoints on the two nodes are different")
    want = a.get("want_engine")
    if not want:
        bad.append("no engine build on this machine. Run arcflash/build.sh or arcflash/ship.sh")
    elif b.get("engine") not in (want, "", None):
        hint.append("rank 1 has a damaged engine copy, the next start repairs it")
    return bad, hint


def clock(a: dict, b: dict) -> int:
    try:
        return int(b["time"]) - int(a["time"])
    except (KeyError, ValueError):
        return 0


def cell(n: dict, key: str) -> str:
    if key == "disk":
        return f"{int(n['disk_kb']) / (1 << 20):.0f}" if n.get("disk_kb", "").isdigit() else "?"
    if key == "rails":
        return ", ".join(f"{x[1]} {x[2]} gid {x[3]} mtu {x[4]} {int(x[5]) // 1000}G {x[6]}" for x in n["links"] if len(x) == 7) or "none"
    if key == "mem":
        return n.get("mem", "?").split(" ")[0]
    if key in ("image", "engine"):
        v = n.get(key, "").replace("sha256:", "")
        return v[:12] or "none"
    if key == "ours":
        return n.get("ours", "none")[:40]
    if key == "foreign":
        return ", ".join(n["foreign"]) or "none"
    if key == "weights":
        if "weights_shards" not in n:
            return "?"
        state = "complete" if n.get("weights_complete") == "1" else f"{n.get('weights_missing')} missing"
        return f"{n['weights_shards']} shards, {state}, {n.get('weights_digest', '')[:8]}"
    return n.get(key) or ("none" if key == "gpu_process" else "?")


def table(nodes: list[dict]) -> str:
    rows = [("", "rank 0", "rank 1")]
    for key, name in ROWS:
        if key == "container_test" and not any(key in n for n in nodes):
            continue
        c = ["0", str(clock(*nodes))] if key == "time" else [cell(n, key) for n in nodes]
        rows.append((name, *c))
    w = [max(len(r[i]) for r in rows) for i in range(2)]
    return "\n".join(f"  {a:<{w[0]}}  {b:<{w[1]}}  {c}".rstrip() for a, b, c in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--container-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--facts", help="read the facts from a file and contact nothing")
    a = ap.parse_args()
    if a.facts:
        with open(a.facts, encoding="utf-8") as f:
            text = f.read()
    else:
        cmd = ["bash", os.path.join(HERE, "lib/doctor_probe.sh")] + (["--container-test"] if a.container_test else [])
        text = subprocess.run(cmd, stdout=subprocess.PIPE, text=True).stdout
    nodes = parse(text)
    bad, hint = judge(nodes)
    if a.json:
        print(json.dumps({"nodes": nodes, "problems": bad, "hints": hint}, indent=1))
    else:
        print(table(nodes) + "\n")
        for m in bad:
            print("  FAIL  " + m)
        for m in hint:
            print("  NOTE  " + m)
        if not bad and not hint:
            print("  nothing to fix")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
