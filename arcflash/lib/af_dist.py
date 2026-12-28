#!/usr/bin/env python3
"""Engine builds as folders named after the engine's sha256: arcflash/dist/<first 12 hex digits>/.

  pack     check a finished build and copy it into a dist folder with manifest.json and SHA256SUMS
  verify   recompute the hashes of a dist folder
  pick     choose the build for a start (by id, by path, or the newest one made from this source tree)
  list     show the builds
  prune    keep the newest N builds
  sources  print the hash of the engine sources in this tree

Runs on Linux and macOS, standard library only. It reads ELF files itself, so no binutils are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time

BUILT = ("nemochonk_engine", "libnc_shm.so")
SOURCE_DIRS = ("src", "include")
NEED = ("libibverbs.so.1", "libcublas", "libcublasLt")


class DistError(Exception):
    pass


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def elf_info(path: str) -> dict:
    """Machine, DT_NEEDED and the highest GLIBC version a 64-bit little endian ELF file asks for."""
    with open(path, "rb") as f:
        d = f.read()
    if d[:4] != b"\x7fELF" or d[4] != 2 or d[5] != 1:
        raise DistError(f"{path} is not a 64-bit little endian ELF file")
    machine = struct.unpack_from("<H", d, 18)[0]
    shoff, = struct.unpack_from("<Q", d, 40)
    shentsize, shnum = struct.unpack_from("<HH", d, 58)
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]

    def cstr(base, off):
        return d[base + off:d.index(b"\0", base + off)].decode()

    needed, glibc = [], (0, 0)
    for s in secs:
        if s[1] == 6:                                    # SHT_DYNAMIC
            stroff = secs[s[6]][4]
            for o in range(s[4], s[4] + s[5], 16):
                tag, v = struct.unpack_from("<qQ", d, o)
                if tag == 0:
                    break
                if tag == 1:
                    needed.append(cstr(stroff, v))
        elif s[1] == 0x6FFFFFFE:                         # SHT_GNU_verneed
            stroff, o = secs[s[6]][4], s[4]
            for _ in range(s[7]):
                _, cnt, _, aux, nxt = struct.unpack_from("<HHIII", d, o)
                a = o + aux
                for _ in range(cnt):
                    _, _, _, name, anext = struct.unpack_from("<IHHII", d, a)
                    if m := re.fullmatch(r"GLIBC_(\d+)\.(\d+)(?:\.\d+)?", cstr(stroff, name)):
                        glibc = max(glibc, (int(m[1]), int(m[2])))
                    a += anext
                o += nxt
    return {"machine": machine, "needed": needed, "glibc_max": f"{glibc[0]}.{glibc[1]}"}


def source_files(root: str) -> list[str]:
    out = []
    for top in SOURCE_DIRS:
        for d, dirs, files in os.walk(os.path.join(root, top)):
            dirs[:] = sorted(x for x in dirs if not x.startswith((".", "__")))
            out += [os.path.relpath(os.path.join(d, f), root) for f in files if not f.startswith(".") and not f.endswith((".pyc", "~"))]
    return sorted(out) + ["Makefile"]


def sources_sha256(root: str) -> str:
    """Names and contents of everything that goes into the engine, so launcher edits do not make a build look old."""
    h = hashlib.sha256()
    for p in source_files(root):
        h.update(p.encode() + b"\0" + sha256(os.path.join(root, p)).encode() + b"\n")
    return h.hexdigest()


def env_names(root: str) -> list[str]:
    """Every NC_ or NCCL_ name that appears as a string in the engine sources."""
    names = set()
    for p in source_files(root):
        with open(os.path.join(root, p), encoding="utf-8", errors="replace") as f:
            names |= set(re.findall(r'"((?:NC|NCCL)_[A-Z0-9_]+)"', f.read()))
    return sorted(names)


def bulk_copies(root: str) -> list[str]:
    """sm_121 kernels with cp.async.bulk were reported to reserve about 1.1 GiB of thread stacks (see CREDITS.md)."""
    hits = []
    for p in source_files(root):
        with open(os.path.join(root, p), encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                if "cp.async.bulk" in line.split("//", 1)[0]:
                    hits.append(f"{p}:{n}")
    return hits


def git(root: str, *args) -> str | None:
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=30)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def git_info(root: str) -> dict:
    head = git(root, "rev-parse", "HEAD")
    if head is None:
        return {"git": None, "dirty": None, "dirty_diff_sha256": None, "upstream": None}
    diff = git(root, "diff", "HEAD", "--", *SOURCE_DIRS, "Makefile") or ""
    other = git(root, "status", "--porcelain", "--untracked-files=all", "--", *SOURCE_DIRS, "Makefile") or ""
    dirty = bool(other.strip())
    base = git(root, "merge-base", "HEAD", "mia/main")
    return {"git": head.strip(), "dirty": dirty, "dirty_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if dirty else None,
            "upstream": base.strip() if base else None}


def write_atomic(path: str, text: str):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def pack(root: str, build: str, dist: str, *, toolkit: str = "", image: str = "") -> str:
    for f in BUILT:
        if not os.path.isfile(os.path.join(build, f)):
            raise DistError(f"{build}/{f} is missing, the build is not complete")
    info = elf_info(os.path.join(build, BUILT[0]))
    if info["machine"] != 183:
        raise DistError("the engine is not an arm64 binary")
    for n in NEED:
        if not any(x.startswith(n) for x in info["needed"]):
            hint = " (libibverbs-dev was missing at build time, so the engine has no RDMA)" if "ibverbs" in n else ""
            raise DistError(f"the engine does not link {n}{hint}")
    if hits := bulk_copies(root):
        raise DistError("cp.async.bulk is not allowed on sm_121a: " + ", ".join(hits[:5]))
    newest = max(os.path.getmtime(os.path.join(root, p)) for p in source_files(root))
    if os.path.getmtime(os.path.join(build, BUILT[0])) < newest:
        raise DistError("a source file is newer than the engine, build again")
    files = {f: sha256(os.path.join(build, f)) for f in BUILT}
    engine = files[BUILT[0]]
    out = os.path.join(dist, engine[:12])
    os.makedirs(out, exist_ok=True)
    for f in BUILT:
        shutil.copyfile(os.path.join(build, f), os.path.join(out, f + ".tmp"))
        os.chmod(os.path.join(out, f + ".tmp"), 0o755)
        os.replace(os.path.join(out, f + ".tmp"), os.path.join(out, f))
    reg = os.path.join(root, "include/af_knobs.def")
    if os.path.isfile(reg):
        with open(reg, encoding="utf-8") as f:
            write_atomic(os.path.join(out, "af_knobs.def"), f.read())
    else:                                                # an unmodified upstream tree, used as the baseline
        write_atomic(os.path.join(out, "af_knobs.def"), "// This engine was built from sources without ArcFlash knobs.\n")
    write_atomic(os.path.join(out, "env_names.txt"), "\n".join(env_names(root)) + "\n")
    for f in ("af_knobs.def", "env_names.txt"):
        files[f] = sha256(os.path.join(out, f))
    man = {"schema": 1, "id": engine[:12], "engine_sha256": engine, "files": files, "sources_sha256": sources_sha256(root),
           **git_info(root), "target": "spark", "toolkit": toolkit or None, "build_image": image or None,
           "needed": info["needed"], "glibc_max": info["glibc_max"], "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_atomic(os.path.join(out, "manifest.json"), json.dumps(man, indent=1) + "\n")
    files["manifest.json"] = sha256(os.path.join(out, "manifest.json"))
    write_atomic(os.path.join(out, "SHA256SUMS"), "".join(f"{h}  {f}\n" for f, h in sorted(files.items())))
    return out


def manifest(folder: str) -> dict:
    try:
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise DistError(f"{folder} has no readable manifest.json: {e}") from e


def verify(folder: str) -> dict:
    man = manifest(folder)
    with open(os.path.join(folder, "SHA256SUMS"), encoding="utf-8") as f:
        sums = dict(reversed(line.rstrip("\n").split("  ", 1)) for line in f if line.strip())
    for name in (*BUILT, "af_knobs.def", "env_names.txt", "manifest.json"):
        if name not in sums:
            raise DistError(f"{folder}/SHA256SUMS does not list {name}")
        got = sha256(os.path.join(folder, name))
        if got != sums[name] or (name in man["files"] and got != man["files"][name]):
            raise DistError(f"{folder}/{name} does not match its recorded sha256")
    if man["engine_sha256"] != sums[BUILT[0]]:
        raise DistError(f"{folder}: the manifest belongs to another engine")
    return man


def builds(dists: list[str]) -> list[tuple[str, dict]]:
    """Newest first. The same id in two places counts once, the first place wins."""
    seen, out = set(), []
    for dist in dists:
        for n in sorted(os.listdir(dist)) if os.path.isdir(dist) else []:
            if re.fullmatch(r"[0-9a-f]{12}", n) and n not in seen and os.path.isfile(os.path.join(dist, n, "manifest.json")):
                seen.add(n)
                out.append((os.path.join(dist, n), manifest(os.path.join(dist, n))))
    return sorted(out, key=lambda x: x[1].get("built_at", ""), reverse=True)


def pick(root: str, dists: list[str], want: str) -> tuple[str, list[str]]:
    if want and ("/" in want):
        return want, []
    every = builds(dists)
    if want:
        hit = [d for d, _ in every if os.path.basename(d).startswith(want)]
        if len(hit) != 1:
            raise DistError(f"AF_ENGINE={want}: {len(hit)} builds match. Available: {', '.join(os.path.basename(d) for d, _ in every) or 'none'}")
        return hit[0], []
    if not every:
        raise DistError("no engine build found. Run arcflash/build.sh, or send one with arcflash/ship.sh")
    src = sources_sha256(root)
    for d, m in every:
        if m.get("sources_sha256") == src:
            return d, []
    return every[0][0], [f"no build of the current engine sources, using the newest one ({os.path.basename(every[0][0])}, commit "
                         f"{(every[0][1].get('git') or 'unknown')[:12]})"]


def prune(dist: str, keep: int, spare: list[str]) -> list[str]:
    """Deletes known files by name and then the empty folder, never a tree."""
    gone = []
    for d, _ in builds([dist])[keep:]:
        if os.path.basename(d) in spare:
            continue
        for f in (*BUILT, "af_knobs.def", "env_names.txt", "SHA256SUMS", "manifest.json"):
            if os.path.isfile(os.path.join(d, f)):
                os.unlink(os.path.join(d, f))
        try:
            os.rmdir(d)
            gone.append(os.path.basename(d))
        except OSError:
            pass
    return gone


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--build", required=True)
    p.add_argument("--dist", required=True)
    p.add_argument("--toolkit", default="")
    p.add_argument("--image", default="")
    p = sub.add_parser("verify")
    p.add_argument("folder")
    p = sub.add_parser("pick")
    p.add_argument("--dist", action="append", required=True)
    p.add_argument("--want", default="")
    p = sub.add_parser("list")
    p.add_argument("--dist", action="append", required=True)
    p = sub.add_parser("prune")
    p.add_argument("--dist", required=True)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--spare", action="append", default=[])
    sub.add_parser("sources")
    a = ap.parse_args()
    if a.cmd == "pack":
        print(pack(a.root, a.build, a.dist, toolkit=a.toolkit, image=a.image))
    elif a.cmd == "verify":
        m = verify(a.folder)
        print(m["engine_sha256"])
    elif a.cmd == "pick":
        d, warn = pick(a.root, a.dist, a.want)
        for w in warn:
            print("WARN " + w, file=sys.stderr)
        print(os.path.abspath(d))
    elif a.cmd == "list":
        src = sources_sha256(a.root)
        for d, m in builds(a.dist):
            tag = "current sources" if m.get("sources_sha256") == src else "other sources"
            print(f"{os.path.basename(d)}  {m['built_at']}  {(m.get('git') or 'no git')[:12]}{'+' if m.get('dirty') else ' '}  {tag}  {d}")
    elif a.cmd == "prune":
        for g in prune(a.dist, a.keep, a.spare):
            print("removed " + g)
    else:
        print(sources_sha256(a.root))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (DistError, OSError) as e:
        print(f"af_dist: {e}", file=sys.stderr)
        sys.exit(1)
