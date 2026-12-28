"""Decides whether an arm is faster than the control. Pure functions, no I/O.

A block is control, arm, arm, control (A B B A). The two controls around the arm show how far the machine drifted in that time, so
every arm visit is compared with the control value interpolated to its own moment. All effects are natural logarithms, positive is better.

A win or a loss has to be larger than three things: 1%, the difference between the controls of its own blocks, and what chance alone does.
For the last one two controls are not enough, they can agree by luck: with visits that vary by 1% the first two rules alone call 13% of
the knobs without any effect a win or a loss. So the run's typical difference between two neighbouring visits with equal settings counts
too. With it that share is about 1%, and more blocks find smaller effects (arcflash/tests/test_ab.py simulates both).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

MIN_EFFECT = 0.01        # smaller effects are never called a win or a loss
RESOLUTION = 0.02        # a run that could not have shown this much does not call anything flat
NOISE_FACTOR = 3.0       # times the typical difference of two equal visits: just under three standard deviations of an effect of one block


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
    means: list = field(default_factory=list)       # the effect of every block
    noise: float = 0.0                  # typical difference between two neighbouring visits with equal settings, see typical()

    @property
    def blocks(self) -> int:
        return len(self.means)

    @property
    def limit(self) -> float:
        """The smallest effect that counts."""
        return max(MIN_EFFECT, self.spread, NOISE_FACTOR * self.noise / math.sqrt(max(1, self.blocks)))

    @property
    def verdict(self) -> str:
        """WIN, LOSS, FLAT: there is no effect that matters, NOISY: this run cannot tell, INCOMPLETE."""
        if self.blocks == 0 or len(self.halves) < 2:
            return "INCOMPLETE"
        parts = self.halves if self.blocks == 1 else self.means
        same_sign = all(h > 0 for h in parts) or all(h < 0 for h in parts)
        if same_sign and abs(self.effect) > self.limit:
            return "WIN" if self.effect > 0 else "LOSS"
        return "NOISY" if abs(self.effect) > MIN_EFFECT or self.limit > RESOLUTION else "FLAT"

    @property
    def percent(self) -> float:
        return (math.exp(self.effect) - 1) * 100

    @property
    def spread_percent(self) -> float:
        return (math.exp(self.spread) - 1) * 100

    @property
    def limit_percent(self) -> float:
        return (math.exp(self.limit) - 1) * 100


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


def typical(blocks) -> float:
    """Median difference between two neighbouring visits with equal settings: the two controls of a block, and its two arm visits. A slow
    drift, which block_effect removes, counts here too, so this is rather too high."""
    d = [abs(after[1] - before[1]) for before, _, after in blocks]
    d += [abs(y[1] - x[1]) for _, arms, _ in blocks for x, y in zip(arms, arms[1:])]
    return median(d) if d else 0.0


def combine(blocks, noise=None) -> Effect:
    """blocks: list of (before, arms, after) as in block_effect. noise: typical() of all blocks of the run, by default of these."""
    e = Effect(noise=typical(blocks) if noise is None else noise)
    for before, arms, after in blocks:
        halves, spread = block_effect(before, arms, after)
        e.halves += halves
        e.means.append(sum(halves) / len(halves))
        e.spread = max(e.spread, spread)
    if e.halves:
        e.effect = sum(e.halves) / len(e.halves)
    return e


def shown(touched: dict[str, Effect], untouched: dict[str, Effect]) -> dict[str, str]:
    """Verdicts of the cases an arm should change. A win or loss that is not larger than what clearly moved in cases the arm cannot change
    is the machine, not the arm. An untouched case that only varies a lot says nothing about the others."""
    floor = max((abs(e.effect) for e in untouched.values() if e.verdict in ("WIN", "LOSS")), default=0.0)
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
