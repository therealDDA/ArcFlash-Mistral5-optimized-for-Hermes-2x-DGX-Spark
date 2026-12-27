#!/usr/bin/env python3
"""Compares checkpoint folders on the two nodes. Self-contained: the launcher pipes it to the worker's python3.

  af_weights.py fingerprint DIR [SIDECAR[,SIDECAR]]   key=value lines: complete, digest (names and sizes), index, shards, missing,
                                                      bytes, sidecar (the first of the names that exists, or none)
  af_weights.py hash DIR      sha256 of every file of the checkpoint, sha256sum format (reads all weights)
"""
import glob
import hashlib
import json
import os
import sys


def checkpoint(d):
    index = next((p for p in ("consolidated.safetensors.index.json", "model.safetensors.index.json") if os.path.isfile(os.path.join(d, p))), "")
    if index:
        with open(os.path.join(d, index), encoding="utf-8") as f:
            shards = sorted(set(json.load(f).get("weight_map", {}).values()))
    else:
        shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.safetensors")))
    meta = [p for p in ("params.json", "config.json", "tekken.json") if os.path.isfile(os.path.join(d, p))]
    return index, shards, meta


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


def fingerprint(d, sidecar=""):
    index, shards, meta = checkpoint(d) if os.path.isdir(d) else ("", [], [])
    h, total, missing = hashlib.sha256(), 0, []
    for n in ([index] if index else []) + meta:
        h.update(f"{n} {file_sha(os.path.join(d, n))}\n".encode())
    for n in shards:
        p = os.path.join(d, n)
        size = os.path.getsize(p) if os.path.isfile(p) else 0
        if not size:
            missing.append(n)
        total += size
        h.update(f"{n} {size}\n".encode())
    ok = bool(shards) and not missing and "tekken.json" in meta and ("params.json" in meta or "config.json" in meta)
    return {"complete": int(ok), "digest": h.hexdigest(), "index": index or "none", "shards": len(shards), "missing": len(missing),
            "bytes": total, "sidecar": next((n for n in sidecar.split(",") if n and os.path.isfile(os.path.join(d, n))), "none")}


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("fingerprint", "hash"):
        sys.exit(__doc__)
    d = sys.argv[2]
    if sys.argv[1] == "fingerprint":
        for k, v in fingerprint(d, sys.argv[3] if len(sys.argv) > 3 else "").items():
            print(f"{k}={v}")
        return
    index, shards, meta = checkpoint(d)
    for n in ([index] if index else []) + meta + shards:
        print(f"{file_sha(os.path.join(d, n))}  {n}", flush=True)


if __name__ == "__main__":
    main()
