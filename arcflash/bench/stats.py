"""Decides whether an arm is faster than the control. Pure functions, no I/O.

A block is control, arm, arm, control (A B B A). The two controls around the arm show how far the machine drifted in that time, so
every arm visit is compared with the control value interpolated to its own moment. All effects are natural logarithms, positive is better.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

MIN_EFFECT = 0.01        # smaller effects are never called a win or a loss
NOISY_SPREAD = 0.02      # controls that differ by more than this say little
SPREAD_FACTOR = 2.0      # an effect has to be this much larger than the difference between the controls


def median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        raise ValueError("median of nothing")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def percentile(xs, p):
    """Nearest rank, p in 0..100."""
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))]


def log_better(value: float, better: str) -> float:
    if not value > 0:
        raise ValueError(f"cannot compare {value}")
    return math.log(value) if better == "higher" else -math.log(value)


@dataclass
class Effect:
    effect: float = 0.0                 # mean over all arm visits
    spread: float = 0.0                 # largest difference between two neighbouring controls
    halves: list = field(default_factory=list)      # the effect of every single arm visit
    blocks: int = 0

    @property
    def limit(self) -> float:
        return max(MIN_EFFECT, SPREAD_FACTOR * self.spread)

    @property
    def verdict(self) -> str:
        if self.blocks == 0 or len(self.halves) < 2:
            return "INCOMPLETE"
        same_sign = all(h > 0 for h in self.halves) or all(h < 0 for h in self.halves)
        if same_sign and abs(self.effect) > self.limit:
            return "WIN" if self.effect > 0 else "LOSS"
        return "NOISY" if self.spread > NOISY_SPREAD else "FLAT"

    @property
    def percent(self) -> float:
        return (math.exp(self.effect) - 1) * 100

    @property
    def spread_percent(self) -> float:
        return (math.exp(self.spread) - 1) * 100


def block_effect(before, arms, after) -> tuple[list, float]:
    """before and after are (time, log value) of the controls, arms is a list of them. Returns (one effect per arm visit, control spread)."""
    (t0, a0), (t1, a1) = before, after
    if t1 <= t0:
        raise ValueError("the second control has to be later than the first")
    out = []
    for t, b in arms:
        if not t0 < t < t1:
            raise ValueError("an arm visit has to lie between its two controls")
        out.append(b - (a0 + (a1 - a0) * (t - t0) / (t1 - t0)))
    return out, abs(a1 - a0)


def combine(blocks) -> Effect:
    """blocks: list of (before, arms, after) as in block_effect."""
    e = Effect()
    for before, arms, after in blocks:
        halves, spread = block_effect(before, arms, after)
        e.halves += halves
        e.spread = max(e.spread, spread)
        e.blocks += 1
    if e.halves:
        e.effect = sum(e.halves) / len(e.halves)
    return e


def shown(touched: dict[str, Effect], untouched: dict[str, Effect]) -> dict[str, str]:
    """Verdicts of the cases an arm should change. A win or loss that is not larger than what moved in cases the arm cannot change is
    the machine, not the arm."""
    floor = max((abs(e.effect) for e in untouched.values() if e.verdict != "INCOMPLETE"), default=0.0)
    out = {}
    for name, e in touched.items():
        v = e.verdict
        out[name] = "NOT SHOWN" if v in ("WIN", "LOSS") and abs(e.effect) <= floor else v
    return out


# ---- token streams -------------------------------------------------------------------------------------------------------------------
def stable(shas: list) -> bool | None:
    """True when every control run of an exactness case gave the same tokens, None with fewer than two runs."""
    return None if len(shas) < 2 else len(set(shas)) == 1


def first_difference(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def decode_window(streams: list) -> dict:
    """streams: one list of token arrival times (seconds) per client. The rate counts only the time in which every client is receiving."""
    if any(len(s) < 2 for s in streams):
        raise ValueError("a stream has fewer than two tokens")
    t0, t1 = max(s[0] for s in streams), min(s[-1] for s in streams)
    if t1 <= t0:
        raise ValueError("the streams never overlapped")
    n = sum(sum(1 for t in s if t0 < t <= t1) for s in streams)
    gaps = [b - a for s in streams for a, b in zip(s, s[1:]) if a >= t0 and b <= t1]
    return {"tok_s": n / (t1 - t0), "window_s": t1 - t0, "tokens": n, "gap_p95_ms": 1000 * percentile(gaps, 95) if gaps else 0.0,
            "gap_max_ms": 1000 * max(gaps, default=0.0)}
