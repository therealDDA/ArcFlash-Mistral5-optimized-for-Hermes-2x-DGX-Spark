#!/usr/bin/env python3
"""Compares the parts of an EMU_ORDER_TRACE file that a test separated with gpuemu_mark().

  order_diff.py TRACE [--same-ok]     exit 1 when a part has the same schedule as the first one (unless --same-ok)
"""
import collections, json, re, sys


def main():
    path, parts = sys.argv[1], []
    for line in open(path, errors="replace"):
        m = re.match(r'\{"op":(\d+),"dev":(\d+),"stream":"([^"]*)","what":"(.*?)","after":\[([\d,]*)\]', line)   # the ranges are not needed
        if m:
            if parts:
                parts[-1][1].append((int(m[1]), m[3], m[4].split("(")[0]))
        elif line.startswith('{"mark"'):
            parts.append((json.loads(line)["mark"], []))
    if not parts:
        sys.exit("no gpuemu_mark() in the trace")
    seq = [(n, [o[1:] for o in sorted(ops)]) for n, ops in parts]
    ref, same = seq[0][1], 0
    print(f"reference {seq[0][0]}: {len(ref)} operations")
    for name, ops in seq[1:]:
        if ops == ref:
            print(f"{name}: SAME SCHEDULE as the reference"); same += 1; continue
        a, b = collections.Counter(ref), collections.Counter(ops)
        k = next((i for i, (x, y) in enumerate(zip(ref, ops)) if x != y), min(len(ref), len(ops)))
        print(f"{name}: {len(ops)} operations, the first difference is number {k}: {ops[k] if k < len(ops) else 'end'} instead of {ref[k] if k < len(ref) else 'end'}")
        for key in sorted(set(a) | set(b)):
            if a[key] != b[key]:
                print(f"    {b[key] - a[key]:+4d}  {key[0]}: {key[1]}")
    sys.exit(1 if same and "--same-ok" not in sys.argv else 0)


if __name__ == "__main__":
    main()
