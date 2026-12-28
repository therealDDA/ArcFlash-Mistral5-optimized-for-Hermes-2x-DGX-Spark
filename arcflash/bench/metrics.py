"""Samples both nodes once per second through bench/env.sh and judges what else happened during a visit.

A line of env.sh sample is: RANK MemAvailable_kB temperature_C clock_MHz utilization_% power_W throttle_bits compute_processes
Lines are stamped when they arrive here, so the clocks of the two nodes do not matter.
"""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

import stats

# NVML clocks event reasons that say the GPU was held back by heat or by the board. Bit 0 is idle, bit 2 the ordinary power limit.
THROTTLE = {0x8: "hardware slowdown", 0x20: "software thermal", 0x40: "hardware thermal", 0x80: "power brake"}
CLOCK_TOLERANCE = 0.03
GAP = 30                    # seconds without a line of a node: a slow nvidia-smi takes up to 10


@dataclass
class Sample:
    at: float
    rank: int
    mem_kb: float | None
    temp: float | None
    clock: float | None
    util: float | None
    watt: float | None
    throttle: int
    processes: int | None


def number(s: str):
    try:
        return float(s)
    except ValueError:
        return None            # "[N/A]"


def parse(line: str, at: float) -> Sample | None:
    f = line.split()
    if len(f) != 8 or f[0] not in ("0", "1"):
        return None
    try:
        bits = int(f[6], 0)
    except ValueError:
        bits = 0
    n = number(f[7])
    return Sample(at, int(f[0]), number(f[1]), number(f[2]), number(f[3]), number(f[4]), number(f[5]), bits, None if n is None else int(n))


class Sampler:
    """Keeps the last hours of samples in memory. Without a command (tests, dry runs) it holds nothing."""
    def __init__(self, command: list | None):
        self.samples: list[Sample] = []
        self.lock = threading.Lock()
        self.p = None
        if command:
            self.p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True)
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            if s := parse(line, time.time()):
                with self.lock:
                    self.samples.append(s)
                    del self.samples[:-40000]

    def between(self, t0: float, t1: float) -> list[Sample]:
        with self.lock:
            return [s for s in self.samples if t0 <= s.at <= t1]

    def wait(self, seconds: float, since: float = 0) -> list[int]:
        """Waits until both nodes have sent a line after `since`. Returns the ranks that have not."""
        end = time.time() + seconds
        while self.p is not None:
            with self.lock:
                missing = {0, 1} - {s.rank for s in self.samples[-200:] if s.at >= since}
            if not missing or time.time() >= end or self.p.poll() is not None:
                return sorted(missing)
            time.sleep(0.05)
        return []

    def hottest(self) -> float | None:
        """The higher of the two latest GPU temperatures, None without recent samples."""
        now = time.time()
        latest = {s.rank: s.temp for s in self.between(now - 10, now) if s.temp is not None}
        return max(latest.values()) if len(latest) == 2 else None

    def close(self):
        if self.p is not None:
            self.p.terminate()
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()


def summary(samples: list) -> dict:
    """Per rank: lowest free memory, clock while busy, highest temperature, power, throttle reasons, compute processes."""
    out = {}
    for r in (0, 1):
        mine = [s for s in samples if s.rank == r]
        busy = [s for s in mine if (s.util or 0) >= 50]
        get = lambda k, xs=mine: [getattr(s, k) for s in xs if getattr(s, k) is not None]
        bits = 0
        for s in mine:
            bits |= s.throttle
        out[f"rank{r}"] = {"samples": len(mine), "mem_avail_min_gib": round(min(get("mem_kb")) / 1048576, 3) if get("mem_kb") else None,
                           "gpu_mhz_p50": stats.median(get("clock", busy)) if get("clock", busy) else None, "gpu_c_max": max(get("temp"), default=None),
                           "watt_p50": stats.median(get("watt", busy)) if get("watt", busy) else None,
                           "throttle": [n for b, n in THROTTLE.items() if bits & b], "processes": max(get("processes"), default=None)}
    return out


def unobserved(samples: list, t0: float, t1: float) -> list[str]:
    """Nodes that nobody watched, for the whole visit or a part of it"""
    out = []
    for r in (0, 1):
        at = sorted(s.at for s in samples if s.rank == r)
        gap = max((b - a for a, b in zip([t0, *at], [*at, t1])), default=0)
        if not at:
            out.append(f"rank {r} was not observed")
        elif gap > GAP:
            out.append(f"rank {r} was not observed for {gap:.0f} s")
    return out


def quarters(samples: list) -> dict:
    """Lowest free memory of each quarter of the time in GiB, per rank. A steady fall is a leak or a growing cache."""
    out = {}
    for r in (0, 1):
        mine = [s for s in samples if s.rank == r and s.mem_kb is not None]
        if len(mine) >= 8:
            k = len(mine) / 4
            out[f"rank{r}"] = [round(min(s.mem_kb for s in mine[int(i * k):int((i + 1) * k)]) / 1048576, 2) for i in range(4)]
    return out


def disturbed(host: dict, before: dict | None = None) -> list[str]:
    """Reasons to repeat a visit. `before` is the summary of the control it is compared with."""
    out = []
    for r in ("rank0", "rank1"):
        h = host.get(r) or {}
        if h.get("throttle"):
            out.append(f"{r}: the GPU was held back ({', '.join(h['throttle'])})")
        if (h.get("processes") or 0) > 1:
            out.append(f"{r}: {h['processes']} compute processes on the GPU, expected one")
        a, b = h.get("gpu_mhz_p50"), ((before or {}).get(r) or {}).get("gpu_mhz_p50")
        if a and b and abs(a - b) / b > CLOCK_TOLERANCE:
            out.append(f"{r}: the GPU ran at {a:.0f} MHz, in the control at {b:.0f} MHz")
    return out
