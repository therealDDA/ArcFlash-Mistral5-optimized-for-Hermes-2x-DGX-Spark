"""Exact finite-tree checks of the Flash block rule with adaptive K and hybrid proposals.

No weights, model or random variates. Fractions represent probabilities exactly.
The oracle appends fresh target samples until a common fixed observation length,
so the assertion is on the full ordered output law, not just first-token counts.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import unittest

Z, O = F(), F(1)
TOK = range(3)


def prob(*weights):
    return tuple(F(x, sum(weights)) for x in weights)


def target(t):
    # Some targets exclude tokens (the effect of min_p). Condition on order.
    i = (len(t) + sum((u + 1) * (j + 2) for j, u in enumerate(t))) % 5
    return [prob(4, 2, 1), prob(1, 6, 0), prob(3, 0, 5), prob(2, 3, 2), prob(0, 0, 1)][i]


def proposal(t, mode):
    if mode == 'equal':
        return target(t)
    if mode == 'copy' or (mode == 'hybrid' and len(t) >= 2) or (mode == 'adapt' and len(t) >= 2 and t[-1:] == (0,)):
        return tuple(F(x == (len(t) + sum(t) + 2) % 3) for x in TOK)
    return (prob(2, 0, 1), prob(2, 5, 1), prob(0, 1, 2))[(len(t) + sum(t)) % 3]


def paths(t, n, mode, mass=O):
    if len(t) == n or (mode == 'adapt' and (t[-2:] == (0, 1) or (len(t) >= 3 and t[-1:] == (2,)))):
        yield t, mass
        return
    for u, q in enumerate(proposal(t, mode)):
        if not q:
            continue
        if mode == 'peek' and u == 0:
            # Invalid: exclude this draft after looking at its sampled value.
            yield t, mass * q
        else:
            yield from paths(t + (u,), n, mode, mass * q)


def verify(path, mode):
    # The terminal draw, backwards hazards and residual mixture are calculated
    # independently for each complete draft as in lm_head_mtp.cu:3961-4146.
    w, residual = [O], []
    for j, x in enumerate(path):
        p, q = target(path[:j]), proposal(path[:j], mode)
        residual.append(tuple(max(Z, w[j] * pi - qi) for pi, qi in zip(p, q)))
        w.append(min(O, w[j] * p[x] / q[x]))
    k = len(path)
    out = Counter()
    for x, px in enumerate(target(path)):
        if px:
            out[path + (x,)] += w[k] * px
    left = O - w[k]
    for j in reversed(range(k)):
        r = residual[j]
        d = sum(r)
        denom = d + O - w[j]
        hazard = O if j == 0 else (d / denom if denom else Z)
        if left * hazard:
            assert d
            for x, rx in enumerate(r):
                if rx:
                    out[path[:j] + (x,)] += left * hazard * rx / d
        left *= O - hazard
    assert not left and sum(out.values()) == O
    return w[1:], out


def pad(t, m, horizon, out):
    if len(t) == horizon:
        out[t] += m
        return
    for u, p in enumerate(target(t)):
        if p:
            pad(t + (u,), m * p, horizon, out)


def check(mode, k):
    oracle, actual = Counter(), Counter()
    pad((), O, k+1, oracle)
    reached = [Z] * k
    kept = [Z] * k
    leaves = 0
    for path, mass in paths((), k, mode):
        leaves += 1
        w, law = verify(path, mode)
        for j, pj in enumerate(w):
            reached[j] += mass * pj
        for part, p in law.items():
            for j in range(len(part)-1):
                kept[j] += mass * p
            if p:
                pad(part, mass * p, k+1, actual)
    assert sum(actual.values()) == sum(oracle.values()) == O
    tv = sum(abs(oracle[t] - actual[t]) for t in product(TOK, repeat=k+1)) / 2
    if mode == 'peek':
        assert tv > 0
    else:
        assert tv == 0 and kept == reached
    return leaves, tv, sum(kept)


class BlockLawTest(unittest.TestCase):
    def test_predictable_proposals(self):
        for mode in ('equal', 'copy', 'mtp', 'hybrid', 'adapt'):
            for k in range(6):
                with self.subTest(mode=mode, k=k):
                    _, tv, expected = check(mode, k)
                    self.assertEqual(tv, 0)
                    self.assertTrue(0 <= expected <= k)
                    if mode == 'equal':
                        self.assertEqual(expected, k)

    def test_looking_at_a_draw_before_deciding_to_keep_it_is_biased(self):
        for k in range(1, 6):
            with self.subTest(k=k):
                _, tv, _ = check('peek', k)
                self.assertEqual(tv, F(4, 21))


if __name__ == '__main__':
    unittest.main()
