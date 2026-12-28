#!/usr/bin/env python3
"""Analyze paired AF_MOE_CENSUS log records offline. Never use their elapsed times as benchmarks.
Example for a run with four 1000-row chunks, one routed launch per block:
    python3 -IB tools/af_moe_census.py rank0.txt rank1.txt --rows 1000 --passes 4
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

TAG = "[af-moe-census]"
FIELDS = set("v i t e h l tile active peak slots c64 c128 observed ok".split())


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def records(lines):
    out = []
    for number, line in enumerate(lines, 1):
        if TAG not in line:
            continue
        parts = line.split(TAG, 1)[1].split()
        need(len(parts) == len(FIELDS) and all(re.fullmatch("[a-z0-9]+=[0-9]+", s) for s in parts),
             f"malformed census at line {number}")
        row = {key: int(value) for key, value in (s.split("=") for s in parts)}
        need(row.keys() == FIELDS and row["v"] == 1 and row["i"] == len(out), f"lost or unsupported record at {number}")
        t, active, peak, slots = (row[k] for k in ("t", "active", "peak", "slots"))
        need(t > 32 and slots == t*10 and 10 <= active <= row["e"] <= 512 and 1 <= peak <= t
             and active+peak-1 <= slots <= active*peak, f"impossible histogram at {number}")
        need(row["ok"] == 1 and row["tile"] in (64, 128)
             and row["observed"] == row["c"+str(row["tile"])], f"wrong device tile count at {number}")
        for tile in (64, 128):
            chunks = row["c"+str(tile)]
            need(max(active, (slots+tile-1)//tile) <= chunks <= active+(slots-active)//tile,
                 f"impossible tile count at {number}")
        need(row["c128"] <= row["c64"] <= 2*row["c128"], f"inconsistent tilings at {number}")
        need(all(row[k] > 0 and row[k] % 128 == 0 for k in ("h", "l")), f"unaligned K128 shape at {number}")
        out.append(row)
    need(out, "no census records")
    return out


def traffic(chunk):
    codes = [r["h"]*r["l"]*7//8 for r in chunk]
    # Scales and signs, matching src/af/cycle_trace.cpp. Calculated sizes, not physical DRAM misses.
    sizes = [p+4*(r["h"]+r["l"])+(2*r["h"]+r["l"])//8 for p, r in zip(codes, chunk)]
    per_u = sum(sizes)
    active = sum(r["active"]*s for r, s in zip(chunk, sizes))
    shared = sum(r["l"]//8 for r in chunk)
    return dict(weighted_unique=active/per_u, unique_code_MB=sum(r["active"]*s for r, s in zip(chunk, codes))/1e6,
                estimated_unique_MB=active/1e6, estimated_tile_MB=sum(r["observed"]*s for r, s in zip(chunk, sizes))/1e6,
                shared_sign_bytes=shared, tiles=sum(r["observed"] for r in chunk), peak=max(r["peak"] for r in chunk))


def compare(left, right, rows, layers=36, experts=512, passes=None):
    need(len(left) == len(right) and left, "rank coverage")
    need(rows > 32 and layers > 0 and 10 <= experts <= 512, "bad expected shape")
    selected = []
    for a,b in zip(left, right):
        need(all(a[k] == b[k] for k in FIELDS-{"h"}) and a["h"]-b["h"] in (0, 128), f"rank mismatch at {a['i']}")
        if a["t"] == rows:
            need(a["e"] == experts, "wrong expert count")
            selected.append((a,b))
    need(selected and len(selected) % layers == 0, "no complete pass at the selected row count")
    if passes is not None:
        need(len(selected) == passes*layers, "unexpected pass count")
    out = []
    shape = None
    for start in range(0, len(selected), layers):
        a,b = zip(*selected[start:start+layers])
        need(a[-1]["i"]-a[0]["i"] == layers-1, "interleaved or partial pass")
        pattern = [(x["h"], y["h"], x["l"], x["tile"]) for x,y in zip(a,b)]
        need(shape is None or pattern == shape, "inconsistent block shapes")
        shape = pattern
        out.append(dict(first=a[0]["i"], rank0=traffic(a), rank1=traffic(b)))
    return dict(rows=rows, layers=layers, experts=experts, all_records=dict(Counter(a["t"] for a in left)), passes=out,
                note="Counts are observed. Byte estimates omit cache effects and repeated kernel loads. Census synchronizes the stream.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--experts", type=int, default=512)
    parser.add_argument("--passes", type=int)
    args = parser.parse_args()
    try:
        need(not args.left.samefile(args.right), "supply two different rank files")
        with args.left.open(errors="replace") as a, args.right.open(errors="replace") as b:
            print(json.dumps(compare(records(a), records(b), args.rows, args.layers, args.experts, args.passes), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
