"""SCALE with nesting effects against the enumerated likelihood of a small hypergraph."""
import unittest
from itertools import combinations

import numpy as np

from scale.direct import fit
from scale.likelihood import INNER, scores
from scale.nested import inside, member

N, ORDERS = 40, (2, 3, 4)


def graph(seed=1):
    """A hypergraph from the model, drawn from the highest order to the lowest."""
    rng = np.random.default_rng(seed)
    theta = np.column_stack((rng.normal(0, 0.4, N), rng.normal(0, 0.6, (N, 2))))
    possible = {m: np.array(list(combinations(range(N), m)), np.int32) for m in ORDERS}
    beta, delta, observed = {2: -4.0, 3: -6.5, 4: -9.0}, {2: 2.5, 3: 3.5}, {}
    for m in reversed(ORDERS):
        s = beta[m] + scores(theta, possible[m], INNER)
        if m < 4:
            larger = np.concatenate([E[:, list(c)] for M, E in observed.items() for c in combinations(range(M), m)])
            s += delta[m] * member(possible[m], np.unique(larger, axis=0))
        observed[m] = possible[m][rng.random(len(s)) < 1 / (1 + np.exp(-s))]
    return possible, observed, np.column_stack((np.zeros(N), rng.normal(0, 0.3, (N, 2))))


class Nesting(unittest.TestCase):
    def setUp(self):
        self.possible, self.observed, self.init = graph()
        self.nested = inside(self.observed)

    def negative_log_likelihood(self, theta, beta, delta):
        total = 0.5 * (theta**2).sum()
        for m, E in self.possible.items():
            s = beta[m] + scores(theta, E, INNER)
            if m in delta:
                s = s + delta[m] * member(E, self.nested[m])
            total += np.logaddexp(0, s).sum() - s[member(E, self.observed[m])].sum()
        return total

    def test_sets(self):
        present = {M: set(map(frozenset, E.tolist())) for M, E in self.observed.items()}
        for m in (2, 3):
            want = {e for e in combinations(range(N), m) if any(f > set(e) for M in present if M > m for f in present[M])}
            self.assertEqual(want, set(map(tuple, self.nested[m].tolist())))
        self.assertEqual(sorted(self.nested), [2, 3])

    def test_enumeration(self):
        options = dict(ridge_z=1.0, ridge_a=1.0, h=1.0, tol=1e-9, tail=5.5, steps=800, ftol=1e-13, gtol=1e-8)
        # The series of three terms leaves a small error in the slopes, and the list of all possible hyperedges leaves none.
        for limit, error in ((0, 0.05), (250_000, 1e-3)):
            theta, beta, info = fit(
                self.observed, N, self.init, nested=self.nested, exact_limit=limit, terms=3, **options
            )
            self.assertTrue(info["converged"])
            value = self.negative_log_likelihood(theta, beta, info["delta"])
            self.assertLess(abs(info["objective"] * sum(map(len, self.observed.values())) / value - 1), 2e-4)
            for name, x in (("beta", beta), ("delta", info["delta"])):
                for m in x:
                    up, down = ({**x, m: x[m] + e} for e in (1e-4, -1e-4))
                    a, b = ((up, info["delta"]), (down, info["delta"])) if name == "beta" else ((beta, up), (beta, down))
                    slope = (self.negative_log_likelihood(theta, *a) - self.negative_log_likelihood(theta, *b)) / 2e-4
                    self.assertLess(abs(slope), error, (limit, name, m))
            for i, j in ((0, 0), (3, 1), (7, 2)):
                e = np.zeros_like(theta)
                e[i, j] = 1e-4
                e -= e.mean(0)  # the fit keeps the columns centered
                slope = self.negative_log_likelihood(theta + e, beta, info["delta"])
                slope -= self.negative_log_likelihood(theta - e, beta, info["delta"])
                self.assertLess(abs(slope / 2e-4), error, (limit, i, j))


if __name__ == "__main__":
    unittest.main()
