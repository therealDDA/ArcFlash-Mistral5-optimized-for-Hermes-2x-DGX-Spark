#!/usr/bin/env python3
"""Rail pairing for the two Sparks. A pure function of two inventories: nothing is contacted.

The engine pairs rail r of rank 0 with rail r of rank 1 by list position, so both ranks must get their adapters in the same subnet
order. The order used here is the network address, which does not depend on how either machine enumerates its devices.

Inventory lines (rank first, written by af_links_probe in lib/nodes.sh):
    0 link <netdev> <hca> <ip/prefix> <gid index or -> <mtu> <Mb/s> <up|down>
    0 addr <netdev> <ip/prefix> <wired|wireless> <Mb/s>
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import sys
from dataclasses import dataclass

MIN_SPEED = 100_000


@dataclass(frozen=True)
class Link:
    dev: str
    hca: str
    ip: ipaddress.IPv4Interface
    gid: int | None
    mtu: int
    speed: int
    state: str


def parse(text: str):
    links, addrs = ([], []), ([], [])
    for line in text.splitlines():
        f = line.split("#", 1)[0].split()
        if len(f) < 2 or f[0] not in ("0", "1"):
            continue
        r = int(f[0])
        try:
            if f[1] == "link" and len(f) == 9:
                links[r].append(Link(f[2], f[3], ipaddress.IPv4Interface(f[4]), None if f[5] == "-" else int(f[5]),
                                     int(f[6]), int(f[7]), f[8]))
            elif f[1] == "addr" and len(f) == 6:
                addrs[r].append((f[2], ipaddress.IPv4Interface(f[3]), f[4], int(f[5])))
        except ValueError:
            raise SystemExit(f"af_links: cannot read inventory line: {line}")
    return links, addrs


def pair(links, addrs, want: int = 2, master: str = "", ifname: str = "") -> dict:
    errors, warnings, notes = [], [], []
    cand = [(a.ip.network, a, b) for a in links[0] for b in links[1] if a.ip.network == b.ip.network and a.ip.ip != b.ip.ip]
    cand.sort(key=lambda r: (int(r[0].network_address), r[0].prefixlen, int(r[1].ip.ip), int(r[2].ip.ip)))
    rails, used = [], (set(), set())
    for net, a, b in cand:
        if a.hca in used[0] or b.hca in used[1]:
            notes.append(f"{a.hca} to {b.hca} on {net} skipped, one of them already carries a rail")
            continue
        used[0].add(a.hca)
        used[1].add(b.hca)
        rails.append((net, a, b))
    if len({r[0] for r in rails}) < len(rails):
        warnings.append("two rails share one subnet, so the kernel may send both over the same port. Give each rail its own subnet")
    if len(rails) > want:
        notes.append(f"{len(rails)} rails found, using the first {want}")
        rails = rails[:want]
    if len(rails) < want:
        seen = ["/".join(sorted({str(x.ip.network) for x in links[r]})) or "none" for r in (0, 1)]
        errors.append(f"{len(rails)} of {want} RDMA rails found (subnets rank 0: {seen[0]}, rank 1: {seen[1]}). "
                      "Fix the links, or accept one rail with AF_RAILS=1")
    for i, (net, a, b) in enumerate(rails):
        for r, x in ((0, a), (1, b)):
            if x.state != "up":
                errors.append(f"rail {i}: {x.dev} on rank {r} is {x.state}")
            if x.speed < MIN_SPEED:
                errors.append(f"rail {i}: {x.dev} on rank {r} runs at {x.speed} Mb/s, needs {MIN_SPEED}")
            if x.gid is None:
                errors.append(f"rail {i}: no RoCE v2 GID for {x.ip.ip} on {x.hca} (rank {r})")
        if a.mtu != b.mtu:
            errors.append(f"rail {i}: MTU {a.mtu} on rank 0 and {b.mtu} on rank 1")
        elif a.mtu < 4200:
            errors.append(f"rail {i}: MTU {a.mtu} is too small for a 4096 byte RoCE MTU, set 9000")
        elif a.mtu < 9000:
            warnings.append(f"rail {i}: MTU {a.mtu}, 9000 is recommended")
    ranks = []
    for r in (0, 1):
        gids = sorted({x[1 + r].gid for x in rails if x[1 + r].gid is not None})
        if len(gids) > 1:
            errors.append(f"rank {r}: the rails have different GID indexes {gids}, the engine takes one per rank. "
                          "Remove the extra address or GID so that both match")
        ranks.append({"hcas": ",".join(x[1 + r].hca for x in rails), "gid": gids[0] if len(gids) == 1 else None, "ifname": ""})
    if not master and rails:
        master = str(rails[0][1].ip.ip)
    if master:
        try:
            m = ipaddress.IPv4Address(master)
        except ValueError:
            errors.append(f"AF_MASTER_ADDR={master!r} is not an IPv4 address")
            m = None
        every = [[(x.dev, x.ip, "wired", x.speed) for x in links[r]] + list(addrs[r]) for r in (0, 1)]
        if m is not None:
            here = [e for e in every[0] if e[1].ip == m]
            there = [e for e in every[1] if m in e[1].network]
            if not here:
                errors.append(f"AF_MASTER_ADDR={master} is not an address of rank 0")
            if not there:
                errors.append(f"rank 1 has no address in the subnet of {master}")
            for r, e in ((0, here), (1, there)):
                if not e:
                    continue
                if e[0][2] == "wireless":
                    errors.append(f"rank {r} reaches {master} over Wi-Fi ({e[0][0]})")
                ranks[r]["ifname"] = e[0][0]
    if ifname:
        for r in (0, 1):
            ranks[r]["ifname"] = ifname
    return {
        "master_addr": master,
        "ranks": ranks,
        "rails": [{"net": str(n), "rank0": {"dev": a.dev, "hca": a.hca, "ip": str(a.ip.ip), "mtu": a.mtu},
                   "rank1": {"dev": b.dev, "hca": b.hca, "ip": str(b.ip.ip), "mtu": b.mtu}} for n, a, b in rails],
        "errors": errors, "warnings": warnings, "notes": notes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rails", type=int, default=2)
    ap.add_argument("--master", default="")
    ap.add_argument("--ifname", default="")
    a = ap.parse_args()
    with open(a.inventory, encoding="utf-8") as f:
        links, addrs = parse(f.read())
    res = pair(links, addrs, a.rails, a.master, a.ifname)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for kind, key in (("FAIL", "errors"), ("WARN", "warnings"), ("INFO", "notes")):
        for m in res[key]:
            print(kind, m)
    for i, r in enumerate(res["rails"]):
        print(f"PASS rail {i} on {r['net']}: {r['rank0']['hca']} {r['rank0']['ip']} to {r['rank1']['hca']} {r['rank1']['ip']}, "
              f"MTU {r['rank0']['mtu']}")
    return 2 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
