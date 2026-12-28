#!/usr/bin/env python3
"""Compares the command rings that both ranks print on SIGUSR2 (AF_OP_RING=1, include/af_op_ring.h) and says where they part.

  op_ring.py RANK0_LOG RANK1_LOG      one line with the verdict, then the last commands around it

Rank 0 numbers every command it sends, rank 1 every command it receives and finishes, so equal numbers are the same command.
"""
from __future__ import annotations

import glob
import os
import re
import sys

REC = re.compile(r"\[af-ring\] (\d+) (\d+) op=(\d+) (?:(end)|a=(-?\d+) b=(-?\d+) c=(-?\d+))\s*$")
BEGIN = re.compile(r"\[af-ring\] rank (\d+) begin, \d+ records, now (\d+)")


def op_names(root: str) -> dict[int, str]:
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "include", "*.h"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if m := re.search(r"enum class TpOp[^{]*\{(.*?)\}", text, re.S):
            out.update({int(n): k for k, n in re.findall(r"(\w+)\s*=\s*(\d+)", m[1])})
        out.update({int(n): k for k, n in re.findall(r"constexpr uint32_t (AF_OP_\w+)\s*=\s*(\d+)", text) if int(n) not in out})
    return out


class Ring:
    def __init__(self):
        self.now = 0
        self.start: dict[int, tuple] = {}     # number -> (time, op, a, b, c)
        self.end: dict[int, int] = {}         # number -> time


def last_ring(text: str) -> Ring | None:
    """The last complete list in a log."""
    done, cur = None, None
    for line in text.splitlines():
        if "[af-ring]" not in line:
            continue
        if m := BEGIN.search(line):
            cur = Ring()
            cur.now = int(m[2])
        elif cur is not None and (m := REC.search(line)):
            if m[4]:
                cur.end[int(m[1])] = int(m[2])
            else:
                cur.start[int(m[1])] = (int(m[2]), int(m[3]), int(m[5]), int(m[6]), int(m[7]))
        elif cur is not None and re.search(r"\[af-ring\] rank \d+ end", line):
            done, cur = cur, None
    return done


def judge(text0: str, text1: str, names: dict[int, str]) -> list[str]:
    r0, r1 = last_ring(text0), last_ring(text1)
    missing = [k for k, r in enumerate((r0, r1)) if r is None]
    if missing:
        return [f"no command ring in the log of rank {' and '.join(map(str, missing))}"]
    if not r0.start or not r1.start:
        return ["no commands yet"]

    def show(rec):
        return f"{names.get(rec[1], 'op ' + str(rec[1]))} (a={rec[2]} b={rec[3]} c={rec[4]})"

    def tail(at):
        out = []
        for n in range(max(at - 5, 1), at + 3):
            x, y = r0.start.get(n), r1.start.get(n)
            if x or y:
                state = "not received" if y is None else f"done in {(r1.end[n] - y[0]) / 1e6:.1f} ms" if n in r1.end else "not finished"
                out.append(f"  {n}: rank 0 {show(x) if x else 'not in its list'}, rank 1 {show(y) if y and x and y[1:] != x[1:] else 'the same' if y and x else show(y) if y else '-'}, {state}")
        return out

    for n in sorted(set(r0.start) & set(r1.start)):
        if r0.start[n][1:] != r1.start[n][1:]:
            return [f"the ranks part at command {n}: rank 0 sent {show(r0.start[n])}, rank 1 got {show(r1.start[n])}"] + tail(n)
    last0, last1 = max(r0.start), max(r1.start)
    ago = (r1.now - r1.start[last1][0]) / 1e9
    more = f", rank 0 has sent {last0 - last1} more" if last0 > last1 else ""
    if last1 not in r1.end:
        return [f"rank 1 is inside command {last1} {show(r1.start[last1])} since {ago:.1f} s{more}"] + tail(last1)
    if last0 > last1:
        return [f"rank 1 finished command {last1} and waits, but rank 0 has sent {last0 - last1} more. The control connection is stuck"] + tail(last1)
    return [f"the ranks are in step: both finished command {last1} {show(r1.start[last1])}, sent {(r0.now - r0.start[last0][0]) / 1e9:.1f} s ago"
            if last0 == last1 else f"in step up to command {last0}, rank 0 was read first"] + tail(last1)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    texts = []
    for p in sys.argv[1:]:
        with open(p, encoding="utf-8", errors="replace") as f:
            texts.append(f.read())
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    print("\n".join(judge(*texts, op_names(root))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
