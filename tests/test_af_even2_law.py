"""Exact joint output laws using the compiled AF_MULTI_EVEN2 scheduler.

Run python3 -IB tests/test_af_even2_law.py build/test_af_even2 after make test-host.
Two lanes have stochastic proposals. The other two have deterministic proposals
and constant retained depths, so their independent output laws factor out.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_af_block_law as law


def sure(t):
    return law.prob(1, 0, 0)


def competition(t):
    # One of two slots is taken by a dummy. Both the first draw's probability
    # and the next distribution's maximum affect who gets the other slot.
    return law.prob(5, 2, 1) if not t else law.prob(*((6, 2, 2), (7, 2, 1), (3, 1, 0))[t[0]])


def odd_row(t):
    # Both dummies stay. A single extra weak odd row loses its proposal.
    return law.prob(5, 2, 1) if not t else law.prob(*((9, 1, 0), (7, 2, 1), (3, 1, 0))[t[0]])


def third(t):
    # Either low second draw cancels both thirds. Potential thirds are
    # integrated out below even when the scheduler skips their wave.
    if not t:
        return sure(t)
    return law.prob(999, 1, 0) if len(t) == 1 else law.prob(2, 3, 5)


def decisions(binary, depths, q, pairs):
    inputs = []
    for (a, _), (b, _) in pairs:
        row = []
        for k, seq, f in zip(depths, (a, b, (0, 0), (0, 0)), (q, q, sure, sure)):
            row.append(k)
            for d in (0, 1):
                if d < k:
                    dist = f(seq[:d])
                    row.extend((float(max(dist)), float(dist[seq[d]])))
                else:
                    row.extend((0, 0))
        inputs.append(" ".join(map(str, row)))
    proc = subprocess.run([binary, "--law"], input="\n".join(inputs) + "\n", text=True,
                          stdout=subprocess.PIPE, check=True, timeout=30)
    output = [tuple(map(int, line.split())) for line in proc.stdout.splitlines()]
    assert len(output) == len(pairs)
    assert all(k[2:] == depths[2:] for k in output)
    return output


def check(binary, q, depths, expected):
    horizon = max(depths) + 1
    oracle = Counter()
    law.pad((), F(1), horizon, oracle)
    target = Counter({(u, v): p * r for u, p in oracle.items() for v, r in oracle.items()})

    @lru_cache(None)
    def padded(seq, f):
        _, outcomes = law.verify(seq, f)
        out = Counter()
        for partial, p in outcomes.items():
            if p:
                law.pad(partial, p, horizon, out)
        assert sum(out.values()) == 1
        return out

    # Substitute only the proposal distribution. Use the parent's exact
    # backward verifier, residuals, target, and fixed-horizon observation.
    with patch.object(law, "proposal", lambda t, f: f(t)):
        for k in depths[2:]:
            assert padded((0,) * k, sure) == oracle
        pairs = list(product(law.paths((), horizon - 1, q), repeat=2))
        choices = decisions(binary, depths, q, pairs)
        histogram = Counter(k[:2] for k in choices)
        assert set(histogram) == expected
        for peek in (False, True):
            actual = Counter()
            for ((a, pa), (b, pb)), (ka, kb, _, _) in zip(pairs, choices):
                # Negative control. Illegally condition the last retention on
                # its own draw so that a weak oracle cannot pass this test.
                if peek and ka == depths[0] and a[ka - 1] == 0:
                    ka -= 1
                for u, p in padded(a[:ka], q).items():
                    mass = pa * pb * p
                    for v, r in padded(b[:kb], q).items():
                        actual[u, v] += mass * r
            assert sum(actual.values()) == sum(target.values()) == 1
            tv = sum(abs(actual[x] - target[x]) for x in actual.keys() | target.keys()) / 2
            if peek:
                assert tv > 0
            else:
                assert tv == 0 and actual == target
            print(q.__name__, "peek" if peek else "compiled", len(pairs), "leaves",
                  len(target), "ordered output pairs", dict(histogram), "exact TV", tv)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    exe = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/test_af_even2").resolve())
    check(exe, competition, (2, 2, 2, 1), {(1, 2), (2, 1)})
    check(exe, odd_row, (2, 2, 2, 2), {(1, 1), (2, 2)})
    check(exe, third, (3, 3, 1, 1), {(2, 2), (3, 3)})
    # With K0 on the fourth lane the first two waves reach just nine rows.
    # The unfiltered third choice of the parent must survive in this case.
    check(exe, third, (3, 3, 1, 0), {(3, 3)})
