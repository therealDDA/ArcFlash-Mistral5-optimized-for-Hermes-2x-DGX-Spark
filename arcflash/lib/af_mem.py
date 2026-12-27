#!/usr/bin/env python3
"""Memory need of a start, per rank, and the verdict against the free memory of both nodes. No GPU, contacts nothing.

The numbers come from tools/memplan.py when it is there (without the checkpoint it uses its own header table). Else a built-in sum:
weights and scratch are arithmetic from the checkpoint headers and the allocation code, the residual (CUDA contexts, graphs, rounding,
exchange buffers) is an ESTIMATE until a boot on hardware replaces it. After a good start --save writes the measured one to a file, and
later starts of the same engine and preset read it with --calib.

Refused is only what cannot work: settings that contradict each other, or less free memory during a large image than the memory guard
allows. While the residual is an estimate, SLACK GiB of that are a warning, because the guard protects the machine in any case.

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
import boot_facts  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
WEIGHTS = (85.278, 88.110)          # GiB, FITQ2 checkpoint with the PCA sidecar, vision tower on rank 1
NO_SIDECAR = 0.331                  # an MXFP4 draft head is loaded instead
SCRATCH_MIB = {2048: 1100, 4096: 1500, 8192: 2100, 16384: 3476, 32768: 6320}     # 16384 and 32768 exact, smaller ones rounded up
VISION_ARENA = 0.868                # rank 1, first 1540 px image
HTTP_GIB = 0.63                     # rank 0
SPLIT_MIB = 339
RESIDUAL = 4.3                      # ESTIMATE, back-solved from upstream's published numbers with an assumed idle Spark
SLACK = 2.5                         # how wrong that may be
MARGIN = 0.3                        # added to a measured residual


RESIDUAL_ROW = ("residual (estimate)", "residual (measured)")


def builtin(plan: dict, sidecar: bool, residual: list | None = None) -> dict:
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
            RESIDUAL_ROW[residual is not None]: int((residual[r] if residual else RESIDUAL) * GIB),
        }
        total = sum(rows.values())
        ranks.append({"rows": rows, "need": total, "counted": total - rows[RESIDUAL_ROW[residual is not None]] - rows["vision arena"]})
    return {"source": "built-in estimate", "ranks": ranks, "errors": []}


def find_memplan() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "memplan.py"), os.path.join(here, "../../tools/memplan.py")):
        if os.path.isfile(p):
            return os.path.normpath(p)
    return ""


def ask_memplan(cmd: list) -> tuple[dict | None, str]:
    """(plan, "") or (None, reason)"""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, str(e)[:200]
    said = (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1][:200]
    if r.returncode not in (0, 3):
        return None, said
    try:
        d = json.loads(r.stdout)
        ranks = [{"rows": p["rows"], "need": int(p["need"]), "lowest": int(p["transient"]),
                  "counted": sum(b for k, b in p["items"].items() if k != "residual" and not k.startswith("shadow_"))} for p in d["ranks"]]
        errors, notes = [str(e) for e in d["errors"]], [str(n) for n in d.get("notes", []) if "no effect on this plan" not in str(n)]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return None, f"output not understood: {e!r}"[:200]
    if len(ranks) != 2 and not errors:
        return None, f"a plan for {len(ranks)} ranks"
    return {"source": "memplan", "ranks": ranks, "errors": errors, "notes": notes}, ""


def from_memplan(path: str, plan: dict, model_dir: str, idle: list, sidecar: bool = True, residual: list | None = None) -> tuple[dict | None, str]:
    """tools/memplan.py of the memory work. It knows the arena, the lazy workspaces and the vision options, and understands the
    launcher's names and the engine's. Returns the plan and "", or None and the reason ("" when there is no such tool)."""
    if not os.path.isfile(path):
        return None, ""
    cmd = [sys.executable, "-I", path, "--json", "--idle-gib", ",".join(f"{x:.2f}" if x else "118.9" for x in idle)]
    if residual:
        cmd += ["--residual-gib", ",".join(f"{x:.3f}" for x in residual)]
    names = ["AF_POOL_TOKENS", "AF_SLOTS", "AF_CTX", "AF_CHUNK", "AF_PREFIX_ENTRIES", "AF_RESERVE_GIB", "AF_MEMGUARD_GIB", "AF_MTP", "AF_HTTP_WORKERS"]
    want = {k: v for k, v in af_config.rank_env(plan, 0, {}) if k.startswith(("AF_", "NC_")) and k != "NC_KV_POOL_PAGES" and v != ""}
    want.update((n, r["value"]) for n, r in plan["knobs"].items() if r["value"] != "")
    want.update((n, af_config.val(plan, n)) for n in names)
    want["PLAN_PCA"] = "1" if sidecar else "0"
    for a, b in want.items():
        cmd += ["--set", f"{a}={b}"]
    if not os.path.isdir(model_dir):
        return ask_memplan(cmd)                             # its built-in header table of the FITQ2 checkpoint
    res, why = ask_memplan(cmd + ["--model-dir", model_dir])
    if res:
        return res, ""
    res, again = ask_memplan(cmd)
    if res:
        res["notes"].append(f"weights are those of the published FITQ2 checkpoint, the files here could not be read ({why})")
    return res, again


def judge(res: dict, idle: list, floor: float, slack: float = SLACK) -> tuple[list[str], list[str]]:
    """(reasons to refuse, warnings)"""
    if not res["ranks"]:
        return list(res["errors"]), []                      # contradicting settings
    bad, warn = [], []
    for r, x in enumerate(res["ranks"]):
        if not idle[r]:
            continue
        need = x["need"] / GIB
        low = min(idle[r] - need, x["lowest"] / GIB if all(idle) and "lowest" in x else 1e9)      # with the shadows the engine will add
        text = f"rank {r} needs {need:.1f} GiB with a large image and has {idle[r]:.1f} free, that leaves {low:.1f} and the memory guard acts below {floor:g}"
        if low < floor - slack:
            bad.append(text + ". Smaller: AF_SLOTS, AF_PREFIX_ENTRIES or AF_POOL_TOKENS. AF_MEM_CHECK=0 starts anyway")
        elif low < floor:
            warn.append(text + ". Part of that is an estimate, so the start goes on")
    if all(idle) and not bad and not warn:
        warn += res["errors"]                               # below the reserve: fewer optional shadows, nothing worse
    return bad, warn


def read_calib(path: str, key: str) -> list | None:
    try:
        with open(path, encoding="utf-8") as f:
            x = json.load(f)[key]["residual_gib"]
        return [float(x[0]) + MARGIN, float(x[1]) + MARGIN]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def save_calib(path: str, key: str, mem: dict, facts: dict, before: list, now: list) -> list:
    """What the pair really took beyond the counted parts. Written only when it is plausible."""
    out = []
    for r in (0, 1):
        out.append(round(before[r] - now[r] - mem["ranks"][r]["counted"] / GIB - boot_facts.shadows_gib(facts[f"rank{r}"]), 2))
    if not all(0.3 <= x <= 12 for x in out):
        raise ValueError(f"implausible residual {out}, not saved")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d.pop(key, None)
    d[key] = {"residual_gib": out, "before_gib": before, "after_gib": now, "source": mem["source"]}
    while len(d) > 20:
        d.pop(next(iter(d)))
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(path + ".tmp", path)
    return out


def table(res: dict, idle: list) -> None:
    keys = list(dict.fromkeys(k for r in res["ranks"] for k in r["rows"]))
    print(f"  {'GiB per rank, source: ' + res['source']:<44} {'rank 0':>9} {'rank 1':>9}")
    for k in keys:
        x = [r["rows"].get(k, 0) for r in res["ranks"]]
        if any(isinstance(y, (int, float)) and y for y in x):
            print(f"  {k[:44]:<44} {x[0] / GIB:>9.2f} {x[1] / GIB:>9.2f}")
    print(f"  {'needed at the peak':<44} {res['ranks'][0]['need'] / GIB:>9.2f} {res['ranks'][1]['need'] / GIB:>9.2f}")
    print(f"  {'free now':<44} " + " ".join(f"{x:>9.2f}" if x else f"{'unknown':>9}" for x in idle))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan")
    ap.add_argument("--idle", default="0,0", help="free GiB of both nodes, 0 = unknown")
    ap.add_argument("--no-sidecar", action="store_true")
    ap.add_argument("--memplan", default=find_memplan())
    ap.add_argument("--out")
    ap.add_argument("--calib", default="", help="file with measured residuals")
    ap.add_argument("--key", default="", help="engine and preset of this start")
    ap.add_argument("--save", nargs=4, metavar=("MEM_JSON", "FACTS_JSON", "BEFORE", "NOW"), help="measure the residual of a running pair")
    a = ap.parse_args()
    if a.save:
        try:
            mem, facts = (json.load(open(p, encoding="utf-8")) for p in a.save[:2])
            before, now = ([float(x) for x in t.split(",")] for t in a.save[2:])
            print("%.2f and %.2f GiB" % tuple(save_calib(a.calib, a.key, mem, facts, before, now)))
        except (OSError, ValueError, KeyError, IndexError) as e:
            print(f"no memory calibration: {e}", file=sys.stderr)
            return 1
        return 0
    with open(a.plan, encoding="utf-8", errors="surrogateescape") as f:
        plan = json.load(f)
    if "derived" not in plan:
        return 1
    idle = [float(x) for x in a.idle.split(",")]
    measured = read_calib(a.calib, a.key)
    res, why = from_memplan(a.memplan, plan, af_config.val(plan, "AF_MODEL_DIR"), idle, not a.no_sidecar, measured)
    if not res:
        res = builtin(plan, not a.no_sidecar, measured)
        if why:
            res["notes"] = [f"tools/memplan.py failed ({why}). The built-in estimate does not know the memory knobs"]
    res["idle"] = idle
    res["refused"], res["warnings"] = judge(res, idle, float(af_config.val(plan, "AF_MEMGUARD_GIB")), 0 if measured else SLACK)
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
