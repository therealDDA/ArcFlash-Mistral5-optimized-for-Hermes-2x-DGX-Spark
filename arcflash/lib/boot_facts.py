#!/usr/bin/env python3
"""Turns the boot logs of both ranks into facts and judges them. Pure: reads text, contacts nothing.

SOURCE holds the literal piece of each engine message a pattern depends on. arcflash/tests/test_boot_facts.py looks every piece up
in src/, so a message that changes upstream fails a test and not a launch.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

SOURCE = {
    "rdma": "Direct ConnectX-7 Full-Mesh RDMA ACTIVE (%d rail%s: %s%s%s, GID=%d, td=%d, dual>=%uKiB, slab=%.1f MiB HOST_NUMA) | ",
    "rdma_speed": "11 KiB AR = %.1f us, 44 KiB AR = %.1f us, 128 KiB AR = %.1f us, 46 MiB RS+AG = %.1f GB/s",
    "kv": "[state] Paged FP8 KV+Idx Pool (%dL): %d physical pages (%lld tokens, %.2f GiB) | %d concurrent slots",
    "alias": "[fitq2] TP=2 scratch alias pool active",
    "vision_remote": "[engine] Vision encoder resident on rank 1",
    "profile": "[engine] Model Profile: %s (TP=%d, rank=%d)",
    "bet1a": "[prefill] Bet 1A BF16 shadow residency (mode=%s, avail=%.2f GiB): admitted %d matrices (%.2f GiB",
    "pca_u8": "[fitq2] Bet #2 0-ULP uint8 PCA rerank shadow enabled (%.1f MiB",
    "optc": "[fitq2] Bet #3 Option-C K128 shadow residency (avail=%.2f GiB): admitted %d matrices (%.2f GiB",
    "ready": "[engine] Ready! Total resident GPU memory: %.2f GiB",
    "daemon": "[daemon] Listening on Unix socket: %s",
    "nccl_off": "Direct ConnectX-7 RDMA disabled or unsupported on >=1 rank (using NCCL).",
    "nccl_slab": "HOST_NUMA slab allocation failed on >=1 rank, falling back to NCCL.",
    "nccl_selftest": "Self-test failed on >=1 rank; unanimously falling back to NCCL.",
    "init_failed": "[error] Engine initialization failed.",
    "knob_problem": "[af] knob problems:",
    "af": "[af] rank %d digest=%016llx",
    "cuda_error": "CUDA error at %s:%d (%s): %s",
}

NUM = r"([0-9.]+)"
PATTERNS = {
    "rdma": re.compile(r"\[rdma\] Rank \d/\d Direct ConnectX-7 Full-Mesh RDMA ACTIVE \((\d+) rails?: ([^,]+), GID=(-?\d+)"),
    "rdma_speed": re.compile(rf"11 KiB AR = {NUM} us, 44 KiB AR = {NUM} us, 128 KiB AR = {NUM} us, 46 MiB RS\+AG = {NUM} GB/s"),
    "kv": re.compile(rf"\[state\] Paged FP8 KV\+Idx Pool \((\d+)L\): (\d+) physical pages \((\d+) tokens, {NUM} GiB\) \| (\d+) concurrent slots"),
    "bet1a": re.compile(rf"Bet 1A BF16 shadow residency \(mode=\S+, avail={NUM} GiB\): admitted (\d+) matrices \({NUM} GiB"),
    "optc": re.compile(rf"Option-C K128 shadow residency \(avail={NUM} GiB\): admitted (\d+) matrices \({NUM} GiB"),
    "u8": re.compile(rf"uint8 PCA rerank shadow enabled \({NUM} MiB"),
    "ready": re.compile(rf"\[engine\] Ready! Total resident GPU memory: {NUM} GiB"),
    "profile": re.compile(r"\[engine\] Model Profile: (.+?) \(TP=(\d+), rank=(\d+)\)"),
    "af": re.compile(r"^\[af\] rank (\d) digest=([0-9a-f]+)(.*)$", re.M),
}
FATAL = {
    "nccl_off": "RDMA is off, the engine fell back to NCCL",
    "nccl_slab": "RDMA slab allocation failed, the engine fell back to NCCL",
    "nccl_selftest": "the RDMA self test failed, the engine fell back to NCCL",
    "init_failed": "engine initialization failed",
    "knob_problem": "the engine rejected a knob",
}
# A healthy pair according to upstream's notes: 16 us, 15.5 us and 21.4 GB/s (their measurement).
LIMITS = {"us_11k": 24.0, "us_44k": 23.3}
MIN_RATE = 18.0


def shadows_gib(f: dict) -> float:
    """The optional copies that the engine admitted."""
    return f.get("bet1a_gib", 0) + f.get("optc_gib", 0) + f.get("pca_u8_gib", 0)


def facts(text: str) -> dict:
    f: dict = {}
    if m := PATTERNS["rdma"].search(text):
        f["rails"], f["hcas"], f["gid"] = int(m[1]), m[2].split("+"), int(m[3])
    if m := PATTERNS["rdma_speed"].search(text):
        f["us_11k"], f["us_44k"], f["us_128k"], f["rs_ag_gbs"] = (float(x) for x in m.groups())
    if m := PATTERNS["kv"].search(text):
        f["kv_layers"], f["kv_pages"], f["kv_tokens"] = int(m[1]), int(m[2]), int(m[3])
        f["kv_gib"], f["slots"] = float(m[4]), int(m[5])
    if m := PATTERNS["bet1a"].search(text):
        f["bet1a_n"], f["bet1a_gib"] = int(m[2]), float(m[3])
    if m := PATTERNS["optc"].search(text):
        f["optc_n"], f["optc_gib"] = int(m[2]), float(m[3])
    if m := PATTERNS["profile"].search(text):
        f["profile"], f["tp"], f["rank"] = m[1], int(m[2]), int(m[3])
    if m := PATTERNS["af"].search(text):
        f["af_digest"], f["af_knobs"] = m[2], m[3].split()
    if m := PATTERNS["ready"].search(text):
        f["ready"], f["resident_gib"] = True, float(m[1])
    f["pca_u8"] = SOURCE["pca_u8"].split(" (")[0] in text
    if m := PATTERNS["u8"].search(text):
        f["pca_u8_gib"] = round(float(m[1]) / 1024, 3)
    f["scratch_alias"] = SOURCE["alias"] in text
    f["vision_remote"] = SOURCE["vision_remote"] in text
    f["daemon"] = "[daemon] Listening on Unix socket:" in text
    f["fatal"] = [msg for key, msg in FATAL.items() if SOURCE[key] in text]
    if m := re.search(r"CUDA error at .*", text):
        f["fatal"].append(m[0].strip())
    return f


def judge(f0: dict, f1: dict, want: dict) -> tuple[str, list, list]:
    """want: rails, kv_tokens, slots, resident_gib (pair or null), vision. Returns (state, problems, warnings)."""
    bad, warn, wait = [], [], []
    for r, f in ((0, f0), (1, f1)):
        bad += [f"rank {r}: {m}" for m in f["fatal"]]
        if "rails" in f and f["rails"] != want["rails"]:
            bad.append(f"rank {r}: RDMA runs on {f['rails']} rail(s) ({'+'.join(f['hcas'])}), expected {want['rails']}")
        for k, lim in LIMITS.items():
            if f.get(k, 0) > lim:
                warn.append(f"rank {r}: {k} is {f[k]:.1f} us, a healthy pair stays below {lim:.0f}")
        if 0 < f.get("rs_ag_gbs", 0) < MIN_RATE and want["rails"] == 2:
            warn.append(f"rank {r}: all-reduce rate is {f['rs_ag_gbs']:.1f} GB/s, a healthy pair reaches {MIN_RATE:.0f} or more")
        if "kv_tokens" in f:
            if f["kv_tokens"] != want["kv_tokens"]:
                bad.append(f"rank {r}: the KV pool has {f['kv_tokens']} tokens, expected {want['kv_tokens']}")
            if f["slots"] != want["slots"]:
                bad.append(f"rank {r}: {f['slots']} slots, expected {want['slots']}")
        if "profile" in f and "flash" not in f["profile"].lower():
            bad.append(f"rank {r}: model profile {f['profile']}, expected Flash")
        if f.get("ready"):
            for key, name in (("rails", "RDMA report"), ("kv_tokens", "KV pool report")):
                if key not in f:
                    bad.append(f"rank {r}: ready, but the {name} is missing from the log")
            if not f["scratch_alias"] and not want.get("arena"):
                warn.append(f"rank {r}: the scratch alias pool is not active")
            plan = (want.get("resident_gib") or [None, None])[r]
            if plan:
                plan += shadows_gib(f)
                if abs(plan - f["resident_gib"]) > 1.0:
                    warn.append(f"rank {r}: {f['resident_gib']:.2f} GiB resident, the memory plan says {plan:.2f}")
        else:
            wait.append(f"rank {r}")
    if f0.get("ready") and not f0["daemon"]:
        wait.append("engine socket")
    if f0.get("ready") and want.get("vision", True) and not (f0["vision_remote"] or f1["vision_remote"]):
        warn.append("the vision encoder did not report itself on rank 1")
    if "af_digest" in f0 and "af_digest" in f1 and f0["af_digest"] != f1["af_digest"]:
        bad.append(f"the ranks run with different ArcFlash knobs ({f0['af_digest']} and {f1['af_digest']})")
    if f0.get("ready") and f1.get("ready"):
        for k, name in (("bet1a_n", "BF16"), ("optc_n", "Option-C"), ("pca_u8", "u8")):
            if f0.get(k) != f1.get(k):
                warn.append(f"{name} shadows differ between the ranks ({f0.get(k)} and {f1.get(k)}), the slower rank sets the pace")
    return ("failed" if bad else "waiting" if wait else "ready"), bad or wait, warn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rank0")
    ap.add_argument("rank1")
    ap.add_argument("--want", required=True, help="JSON file or JSON text")
    ap.add_argument("--out", help="write the facts as JSON")
    a = ap.parse_args()
    want = json.loads(a.want) if a.want.lstrip().startswith("{") else json.load(open(a.want, encoding="utf-8"))
    f = [facts(open(p, encoding="utf-8", errors="replace").read()) for p in (a.rank0, a.rank1)]
    state, why, warn = judge(f[0], f[1], want)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"state": state, "rank0": f[0], "rank1": f[1], "problems": why if state == "failed" else [], "warnings": warn}, fh, indent=1)
    print(state)
    for m in why:
        print(("FAIL " if state == "failed" else "WAIT ") + m)
    if state != "waiting":
        for m in warn:
            print("WARN " + m)
    return {"ready": 0, "failed": 1, "waiting": 10}[state]


if __name__ == "__main__":
    sys.exit(main())
