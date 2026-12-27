#!/usr/bin/env python3
"""Memory need of a start, per rank, and the verdict against the free memory of both nodes. No GPU, contacts nothing.

The numbers come from tools/memplan.py when it is there (without the checkpoint it uses its own header table). Else a built-in sum:
weights and scratch are arithmetic from the checkpoint headers and the allocation code, the residual (CUDA contexts, graphs, rounding,
exchange buffers) is an ESTIMATE until a boot on hardware replaces it.

Exit code: 0 fits or free memory unknown, 3 does not fit, 1 error.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_config  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
WEIGHTS = (85.278, 88.110)          # GiB, FITQ2 checkpoint with the PCA sidecar, vision tower on rank 1
NO_SIDECAR = 0.331                  # an MXFP4 draft head is loaded instead
SCRATCH_MIB = {2048: 1100, 4096: 1500, 8192: 2100, 16384: 3476, 32768: 6320}     # 16384 and 32768 exact, smaller ones rounded up
VISION_ARENA = 0.868                # rank 1, first 1540 px image
HTTP_GIB = 0.63                     # rank 0
SPLIT_MIB = 339
RESIDUAL = 4.3                      # ESTIMATE


def builtin(plan: dict, sidecar: bool) -> dict:
    v = lambda n: af_config.val(plan, n)
    cap = af_config.capacity(plan)
    chunk = int(v("AF_CHUNK"))
    scratch = next(mib for rows, mib in sorted(SCRATCH_MIB.items()) if rows >= min(chunk, 32768)) * MIB
    ranks = []
    for r in (0, 1):
        rows = {
            "weights": int((WEIGHTS[r] + (0 if sidecar else NO_SIDECAR)) * GIB),
            "KV pool, slots, prefix entries": cap["total"],
            "scratch": scratch,
            "split KV buffers": SPLIT_MIB * MIB if af_config.kv_split(plan) else 0,
            "vision arena": int(VISION_ARENA * GIB) if r == 1 else 0,
            "HTTP workers": int(HTTP_GIB * GIB) if r == 0 else 0,
            "residual (estimate)": int(RESIDUAL * GIB),
        }
        ranks.append({"rows": rows, "need": sum(rows.values())})
    return {"source": "built-in estimate", "ranks": ranks, "errors": [], "judged": False}


def find_memplan() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "memplan.py"), os.path.join(here, "../../tools/memplan.py")):
        if os.path.isfile(p):
            return os.path.normpath(p)
    return ""


def from_memplan(path: str, plan: dict, model_dir: str, idle: list, sidecar: bool = True) -> dict | None:
    """tools/memplan.py of the memory work. Its verdict counts, because it knows the arena, the lazy workspaces and the vision options.
    It understands the launcher's names and the engine's, and notes the settings that have no effect on memory."""
    if not os.path.isfile(path):
        return None
    cmd = [sys.executable, "-I", path, "--json", "--idle-gib", ",".join(f"{x:.2f}" if x else "118.9" for x in idle)]
    if os.path.isdir(model_dir):
        cmd += ["--model-dir", model_dir]                   # else its built-in header table of the FITQ2 checkpoint
    names = ["AF_POOL_TOKENS", "AF_SLOTS", "AF_CTX", "AF_CHUNK", "AF_PREFIX_ENTRIES", "AF_RESERVE_GIB", "AF_MEMGUARD_GIB", "AF_MTP", "AF_HTTP_WORKERS"]
    want = {k: v for k, v in af_config.rank_env(plan, 0, {}) if k.startswith(("AF_", "NC_")) and k != "NC_KV_POOL_PAGES" and v != ""}
    want.update((n, r["value"]) for n, r in plan["knobs"].items() if r["value"] != "")
    want.update((n, af_config.val(plan, n)) for n in names)
    want["PLAN_PCA"] = "1" if sidecar else "0"
    for a, b in want.items():
        cmd += ["--set", f"{a}={b}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout)
        ranks = [{"rows": p["rows"], "need": int(p["need"])} for p in d["ranks"]]
        errors, notes = [str(e) for e in d["errors"]], [str(n) for n in d.get("notes", []) if "no effect on this plan" not in str(n)]
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
        return None
    if r.returncode not in (0, 3) or (len(ranks) != 2 and not errors):
        return None
    return {"source": "memplan", "ranks": ranks, "errors": errors, "notes": notes, "judged": all(idle) or len(ranks) != 2}


def judge(res: dict, idle: list, floor: float) -> list[str]:
    if res["judged"]:
        return list(res["errors"])
    out = []
    for r in (0, 1):
        need = res["ranks"][r]["need"] / GIB + floor
        if idle[r] and idle[r] < need:
            out.append(f"rank {r} needs {need:.1f} GiB free (with the {floor:g} GiB guard floor) and has {idle[r]:.1f}")
    return out


def table(res: dict, idle: list) -> None:
    keys = list(dict.fromkeys(k for r in res["ranks"] for k in r["rows"]))
    print(f"  {'GiB, source: ' + res['source']:<44} {'rank 0':>9} {'rank 1':>9}")
    for k in keys:
        x = [r["rows"].get(k, 0) for r in res["ranks"]]
        if any(isinstance(y, (int, float)) and y for y in x):
            print(f"  {k[:44]:<44} {x[0] / GIB:>9.2f} {x[1] / GIB:>9.2f}")
    print(f"  {'needed at the peak':<44} {res['ranks'][0]['need'] / GIB:>9.2f} {res['ranks'][1]['need'] / GIB:>9.2f}")
    print(f"  {'free now':<44} " + " ".join(f"{x:>9.2f}" if x else f"{'unknown':>9}" for x in idle))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--idle", default="0,0", help="free GiB of both nodes, 0 = unknown")
    ap.add_argument("--no-sidecar", action="store_true")
    ap.add_argument("--memplan", default=find_memplan())
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.plan, encoding="utf-8", errors="surrogateescape") as f:
        plan = json.load(f)
    if "derived" not in plan:
        return 1
    idle = [float(x) for x in a.idle.split(",")]
    res = from_memplan(a.memplan, plan, af_config.val(plan, "AF_MODEL_DIR"), idle, not a.no_sidecar) or builtin(plan, not a.no_sidecar)
    res["idle"], res["refused"] = idle, judge(res, idle, float(af_config.val(plan, "AF_MEMGUARD_GIB")))
    if not res["ranks"]:
        print("  no plan: " + "; ".join(res["refused"]))
    else:
        table(res, idle)
    for n in res.get("notes", []):
        print("  note: " + n)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return 3 if res["refused"] else 0


if __name__ == "__main__":
    sys.exit(main())
