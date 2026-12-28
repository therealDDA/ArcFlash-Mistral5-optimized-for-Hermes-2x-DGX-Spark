#!/usr/bin/env python3
"""Compares checkpoint folders on the two nodes. Self-contained: the launcher pipes it to the worker's python3.

  af_weights.py fingerprint DIR [SIDECAR[,SIDECAR]]   key=value lines: complete, digest (names and sizes), index, shards, missing,
                                                      bytes, sidecar (the first of the names that exists, or none)
  af_weights.py hash DIR      sha256 of every file of the checkpoint, sha256sum format (reads all weights)
  af_weights.py files [--nvme] PATH[:PATH...]         "ok|FAIL <tab> text" for each path. A folder with safetensors needs every shard of its
                                                      index in the length its header demands. --nvme: folders have to be on an internal NVMe disk
"""
import glob
import hashlib
import json
import os
import shutil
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


def wanted_size(p):
    """The length a safetensors file has to have according to its header, None without a valid header. Finds copies that stopped halfway."""
    try:
        with open(p, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 2 <= n <= 100 << 20:
                return None
            h = json.loads(f.read(n))
        return 8 + n + max((t["data_offsets"][1] for k, t in h.items() if k != "__metadata__"), default=0)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def on_nvme(path, sysfs=None):
    """(True, "") when every disk below the path is an internal NVMe disk, else (False, what it is)"""
    sysfs = sysfs or os.environ.get("ARCFLASH_SYSFS") or "/sys"
    dev = os.stat(path).st_dev
    top = os.path.join(sysfs, "dev/block", f"{os.major(dev)}:{os.minor(dev)}")
    if not os.path.exists(top):
        return False, "a file system without a disk of this machine"

    def disks(node):
        below = glob.glob(os.path.join(glob.escape(node), "slaves/*"))          # encrypted and logical volumes
        return [d for b in below for d in disks(os.path.realpath(b))] or [node]
    bad = [d for d in disks(os.path.realpath(top)) if "/nvme" not in d or "/usb" in d]
    return not bad, "" if not bad else "the disk " + os.path.basename(bad[0]) + (" on USB" if "/usb" in bad[0] else "")


def look(path, nvme):
    """(ok, text) for one path"""
    p = os.path.expanduser(path)
    if not os.path.exists(p):
        return False, f"{path} is missing"
    if not os.path.isdir(p):
        return bool(os.path.getsize(p)), path + ("" if os.path.getsize(p) else " is empty")
    if not os.listdir(p):
        return False, f"{path} is an empty folder"
    where = [p]
    text = path
    index, shards, _ = checkpoint(p)
    if shards:
        missing = [n for n in shards if not os.path.isfile(os.path.join(p, n))]
        if missing:
            return False, f"{path}: {len(missing)} of {len(shards)} shards missing, first {missing[0]}"
        short = [n for n in shards if wanted_size(os.path.join(p, n)) != os.path.getsize(os.path.join(p, n))]
        if short:
            return False, f"{path}: {len(short)} of {len(shards)} shards have a wrong length, first {short[0]}"
        where += sorted({os.path.dirname(os.path.realpath(os.path.join(p, n))) for n in shards})        # links into a cache
        size = sum(os.path.getsize(os.path.join(p, n)) for n in shards)
        text = f"{path}: {len(shards)} shards{' as in the index' if index else ', no index to compare with'}, {size / 2**30:.1f} GiB"
    if nvme:
        for d in where:
            ok, what = on_nvme(d)
            if not ok:
                return False, f"{text} on {what}, not on the internal NVMe disk"
    return True, text


def room(home=None):
    """Free space where weights belong, for the message about files that are not there"""
    home = home or os.path.expanduser("~")
    return f"{home} has {shutil.disk_usage(home).free / 2**30:.0f} GiB free" + ("" if on_nvme(home)[0] else " and is not on NVMe either")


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
    if len(sys.argv) < 3 or sys.argv[1] not in ("fingerprint", "hash", "files"):
        sys.exit(__doc__)
    if sys.argv[1] == "files":
        for p in filter(None, sys.argv[-1].split(":")):
            ok, text = look(p, "--nvme" in sys.argv[2:-1])
            if not ok and "--nvme" in sys.argv[2:-1]:
                text += ". " + room()
            print(f"{'ok' if ok else 'FAIL'}\t{text}")
        return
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
