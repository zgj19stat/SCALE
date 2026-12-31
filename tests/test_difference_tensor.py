"""Difference sampling for the tensor model on nine vertices, against enumeration."""
from itertools import combinations
import unittest

import numpy as np
from scipy.special import expit

from scale.difference_tensor import CrossProposal, DifferenceObjective, Known, Mellin, make_draws
from scale.tensor import tensor_layer_loss

N, R = 9, 2
KEYS = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)]


def every(tail, head):
    return np.array([t + tuple(N + j for j in h) for t in combinations(range(N), tail)
                     for h in combinations([i for i in range(N) if i not in t], head)], np.int32)


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.w = 1.1 * self.rng.normal(size=(2 * N, R))
        self.b = np.array([-1., -2., -1.5, -3., -2.5])
        self.edges = {k: every(*k) for k in KEYS}
        self.mellin = Mellin()

    def test_known_part(self):
        mellin, slope = self.mellin, expit(self.b)

        def h(x):
            nodes = np.exp(np.multiply.outer(np.log(np.abs(x)), mellin.z))
            return x / 4 + np.sign(x) * (nodes @ mellin.weight).real

        def direct(w):
            return sum(s * (.5 + sum(h(np.prod(w[self.edges[k]][:, :, l], 1) / sum(k)**.5) for l in range(R))).sum()
                       for s, k in zip(slope, KEYS))

        gradient = np.zeros_like(self.w)
        value, _ = Known(N, R, KEYS, mellin)(self.w, slope, gradient)
        self.assertAlmostEqual(value / direct(self.w), 1., places=9)
        for i, l in ((0, 0), (4, 1), (9, 0), (17, 1)):
            e = np.zeros_like(self.w)
            e[i, l] = 1e-5
            self.assertAlmostEqual(gradient[i, l], (direct(self.w + e) - direct(self.w - e)) / 2e-5, places=4)

    def test_draw_probabilities(self):
        proposal = CrossProposal(self.w, 2, 3)
        for k, edges in self.edges.items():
            self.assertAlmostEqual(proposal.probabilities(k, edges).sum(), 1., places=9)

    def test_mean(self):
        """The sum over all possible hyperedges is recovered exactly from all of them and on average from random draws."""
        gradient, slopes, value = np.zeros_like(self.w), np.zeros(len(KEYS)), 0.
        for i, k in enumerate(KEYS):
            m = len(self.edges[k])
            v, slopes[i] = tensor_layer_loss(self.w, self.b[i], self.edges[k], np.zeros(m, bool), np.zeros(m), gradient)
            value += v
        truth = np.r_[value, gradient.ravel(), slopes]
        observed = {k: e[self.rng.choice(len(e), 6, replace=False)] for k, e in self.edges.items()}

        def normalizer(draws):
            v, g, d = DifferenceObjective(N, R, observed, draws, 1., 1., self.mellin).normalizer(self.w, self.b)
            return np.r_[v, g.ravel(), d]

        whole = normalizer({k: (e, np.ones(len(e))) for k, e in self.edges.items()})
        np.testing.assert_allclose(whole, truth, atol=1e-6 * np.abs(truth).max())
        proposal = CrossProposal(self.w + .2, 2, 3)
        found = np.array([normalizer(make_draws(proposal, observed, 5, t, 3)) for t in range(300)])
        z = (found.mean(0) - truth) / (found.std(0, ddof=1) / len(found)**.5)
        self.assertLess(np.abs(z).max(), 4.5)

    def test_gradient(self):
        observed = {k: e[self.rng.choice(len(e), 6, replace=False)] for k, e in self.edges.items()}
        objective = DifferenceObjective(N, R, observed, make_draws(CrossProposal(self.w, 2, 3), observed, 20, 9, 3), 1., 1.,
                                        self.mellin)
        x = np.r_[self.w.ravel(), self.rng.normal(size=4), self.rng.normal(size=len(KEYS))]
        _, gradient = objective(x)
        for direction in self.rng.normal(size=(3, len(x))):
            e = 1e-6 * direction
            finite = (objective(x + e)[0] - objective(x - e)[0]) / 2e-6
            self.assertAlmostEqual(finite / (gradient @ direction), 1., places=5)


if __name__ == "__main__":
    unittest.main()
