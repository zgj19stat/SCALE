"""Difference sampling on small hypergraphs: known part, mean and gradient against enumeration, and the maximizer."""
from itertools import combinations
import unittest

import numpy as np

from scale.difference import Draws, expansion, fit_difference, target_loss
from scale.domain import lex_rank
from scale.fit import sample_batches
from scale.generate import generate
from scale.heavy import edge_scores
from scale.lattice import Layer
from scale.likelihood import HYPERBOLIC, TRIADIC, optimize

N, M = 14, 3


class DifferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.edges = np.array(list(combinations(range(N), M)), np.int64)
        self.phi = np.c_[rng.normal(0, .4, N), rng.normal(0, .5, (N, 2))]
        self.phi -= self.phi.mean(0)
        self.move = .1 * rng.normal(size=self.phi.shape)
        self.theta = self.phi + self.move
        self.gamma, self.beta, self.shift = -2., -1.8, .2

    def odds(self, edges):
        s = np.empty(len(edges))
        edge_scores(self.phi, edges, 1., s)
        return np.exp(self.gamma + s)

    def known(self):
        """Second-order expansion of the sum of the working odds over all possible hyperedges, from the lattice, without its
        constant, which cancels in the mean of the sampled differences."""
        layer = Layer(N, 2, M, 1, .8, 1e-13, 8., False, .1).select(self.phi)

        def total(phi):
            value, gradient = layer.value(phi)
            c = np.exp(self.gamma + value)
            return c, c * gradient

        c, g = total(self.phi)
        e, v, t = 1e-4, self.move, self.shift
        curvature = (total(self.phi + e * v)[1] - total(self.phi - e * v)[1]) / (2 * e)
        first = (g * v).sum()
        return c * (t + t * t / 2) + first * (1 + t) + (curvature * v).sum() / 2, (1 + t) * g + curvature

    def test_known_part(self):
        gradient = np.zeros_like(self.phi)
        value, _ = expansion(self.phi, self.move, self.shift, self.edges, self.odds(self.edges), gradient)
        lattice, slope = self.known()
        self.assertAlmostEqual(lattice / value, 1., places=8)
        np.testing.assert_allclose(slope, -gradient, atol=1e-6 * np.abs(gradient).max())

    def test_mean_and_gradient(self):
        """Known part plus the average sampled difference over 600 sets of 60 draws against the sum over all hyperedges."""
        lattice, slope = self.known()
        for target in (HYPERBOLIC, TRIADIC):
            expected = np.zeros_like(self.theta)
            none = np.zeros(len(self.edges), bool), np.zeros(len(self.edges))
            value, derivative = target_loss(self.theta, self.beta, self.edges.astype(np.int32), *none, None, target, expected)
            found = []
            for seed in range(600):
                D, g = Draws(self.phi, M, 60, seed), np.zeros_like(self.theta)
                none = np.zeros(len(D.E), bool), np.zeros(len(D.E))
                f, d = target_loss(self.theta, self.beta, D.E, *none, D.w, target, g)
                s, _ = expansion(self.phi, self.move, self.shift, D.E64, D.w * self.odds(D.E64), g)
                found.append(np.r_[lattice + f - s, (slope + g).ravel()])
            found, truth = np.array(found), np.r_[value, expected.ravel()]
            z = (found.mean(0) - truth) / (found.std(0, ddof=1) / len(found)**.5)
            self.assertLess(np.abs(z).max(), 4.5)

    def test_maximizer(self):
        """With many draws the fit is close to the maximizer over every possible hyperedge that L-BFGS-B reaches from it."""
        n = 80
        graph = generate(n, (2, 3), 7, target=HYPERBOLIC, dyad=8)
        estimate, _ = fit_difference(graph, 7, 200, reach=6.)
        edges, layers = {}, {}
        for m, observed in graph.observed.items():
            edges[m] = np.array(list(combinations(range(n), m)), np.int32)
            present = np.isin(lex_rank(edges[m], n, m), lex_rank(np.sort(observed, axis=1), n, m))
            layers[m] = sample_batches(edges[m], present, np.zeros(len(present)), None)
        full = optimize(estimate.theta, layers, {m: len(e) for m, e in graph.observed.items()}, graph.expected,
                        previous=estimate.beta, steps=1000, target=HYPERBOLIC, balance_vertices=True, ridge=1.)
        self.assertTrue(full.optimizer["converged"])
        for m, e in edges.items():
            p, q = estimate.predict(m, e), full.predict(m, e)
            self.assertLess(np.sqrt(((p - q)**2).sum() / (q**2).sum()), .05)


if __name__ == "__main__":
    unittest.main()
