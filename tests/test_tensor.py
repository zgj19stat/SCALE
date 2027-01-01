"""The tensor model with positive coordinates on nine vertices, with and without the basis of the plane, against enumeration."""
import unittest

import numpy as np

from scale.tensor import Absent, circle, coordinates, every, fit, fit_uniform, scores

N, R = 9, 2
KEYS = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)]


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.x = .6 * self.rng.normal(size=(2 * N, R))
        self.edges = {k: every(N, k) for k in KEYS}

    def score(self, x, k):
        return scores(x, self.edges[k], np.empty((len(self.edges[k]), x.shape[1])))

    def test_power_sums(self):
        for r in (1, 2, 3):
            x = .6 * self.rng.normal(size=(2 * N, r))
            o = Absent(N, r, dict.fromkeys(KEYS, 1), exact=0)
            direct = {k: [np.logaddexp.reduce(q * self.score(x, k)) for q in (1, 2, 3)] for k in KEYS}
            for q in (1, 2, 3):
                np.testing.assert_allclose(o.power(x, q, KEYS)[0], [direct[k][q - 1] for k in KEYS], rtol=1e-12)
            found = o.logs(x, dict.fromkeys(KEYS, 3))[0]  # moment matrices for one vertex on each side
            np.testing.assert_allclose([found[k] for k in KEYS], [direct[k] for k in KEYS], rtol=1e-12)

    def test_value_and_gradient(self):
        """Three terms agree with the enumerated series, the listed pairs of sizes with the logarithm, and both with their derivatives."""
        for exact in (0, 10**9):
            o = Absent(N, R, dict.fromkeys(KEYS, .5), .9, exact)
            o.terms = dict.fromkeys(o.terms, 3)

            def direct(x, beta):
                out = 0.
                for k in KEYS:
                    u = np.exp(beta[k] + self.score(x, k))
                    out += .9 * (np.log1p(u) if exact else u - u**2 / 2 + u**3 / 3).sum()
                return out

            g = np.zeros_like(self.x)
            value, beta = o(self.x, g), dict(o.beta)
            self.assertAlmostEqual(value / direct(self.x, beta), 1., places=11)
            for d in self.rng.normal(size=(4, 2 * N, R)):
                e = 1e-5 * d
                self.assertAlmostEqual((g * d).sum(), (direct(self.x + e, beta) - direct(self.x - e, beta)) / 2e-5, places=7)
            for k in KEYS:  # expected number of hyperedges
                u = np.exp(beta[k] + self.score(self.x, k))
                self.assertAlmostEqual(.9 * (u / (1 + u) if exact else u - u**2 + u**3).sum(), .5, places=9)

    def test_fits(self):
        """Uniform sampling of every possible hyperedge reaches the optimum of the fit."""
        observed = {k: E[self.rng.choice(len(E), 4, replace=False)] for k, E in self.edges.items()}
        for basis, d in ((None, R), (circle(5), 3)):
            x0 = .1 * self.rng.normal(size=(2 * N, d))
            _, _, a = fit(observed, N, x0, basis, ridge=3.)
            _, _, b = fit_uniform(observed, N, x0, 1, 10_000., basis, ridge=3.)
            self.assertTrue(a["converged"] and b["converged"])
            self.assertAlmostEqual(a["objective"] / b["objective"], 1., places=5)

    def test_plane(self):
        """With many directions the odds depend on the positions only through the length of their sum."""
        theta, angle = .6 * self.rng.normal(size=(2 * N, 3)), .7
        turned = theta.copy()
        turned[:, 1:] = theta[:, 1:] @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        a, b = (self.score(coordinates(t, circle(24)), (2, 3)) for t in (theta, turned))
        np.testing.assert_allclose(a, b, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
