"""SCALE against enumeration: sums and gradients, the listed hyperedges, the maximizer, the information and the kernels."""
from itertools import combinations, product
from math import comb, sqrt
import unittest

import numpy as np

from scale.direct import fit as scale_fit
from scale.fit import fit
from scale.generate import generate, rng_for
from scale.heavy import above, edge_gradients, edge_scores
from scale.information import full_information
from scale.kernels import fast_loss
from scale.lattice import Layer
from scale.lattice_directed import DirectedLayer
from scale.likelihood import DISTANCE, INNER, layer_loss, scores, spectral


def every(n, m):
    return np.array(list(combinations(range(n), m)), np.int64)


def every_directed(n, tail, head):
    return np.array([t + tuple(n + j for j in h) for t in combinations(range(n), tail)
                     for h in combinations([i for i in range(n) if i not in t], head)], np.int64)


class SumTests(unittest.TestCase):
    """Logarithm of sum_e exp(q s_e) and its gradient on fine lattices."""

    def compare(self, layer, theta, edges, q, shift):
        value, gradient = layer.select(theta).value(theta)
        s, expected = np.empty(len(edges)), np.zeros_like(theta)
        edge_scores(theta, edges, shift, s)
        weight = np.exp(q * s)
        edge_gradients(theta, edges, q * weight / weight.sum(), shift, expected)
        self.assertAlmostEqual(value, np.log(weight.sum()), places=9)
        np.testing.assert_allclose(gradient, expected, atol=1e-9)
        return s

    def test_inner_product_and_squared_distance(self):
        rng = np.random.default_rng(1)
        for r, m in ((2, 2), (2, 3), (2, 5), (3, 3)):
            theta = np.c_[rng.normal(0, .5, 12), rng.normal(0, .7, (12, r))]
            edges = every(12, m)
            for shift, target in ((1., INNER), (float(m), DISTANCE)):
                for q in (1, 2):
                    s = self.compare(Layer(12, r, m, q, .8, 1e-13, 8., r >= 3, .1, shift), theta, edges, q, shift)
                np.testing.assert_allclose(s, scores(theta, edges.astype(np.int32), target), atol=1e-12)

    def test_directed(self):
        rng = np.random.default_rng(2)
        theta = np.c_[rng.normal(0, .5, 20), rng.normal(0, .7, (20, 2))]
        for key in product((1, 2, 3), repeat=2):
            self.compare(DirectedLayer(10, 2, key, 1, .8, 1e-13, 8., False, .1), theta, every_directed(10, *key), 1, 1.)

    def test_listed_hyperedges(self):
        rng = np.random.default_rng(3)
        theta = np.c_[rng.normal(0, .8, 16), rng.normal(0, 1., (16, 2))]
        for m in (2, 3, 4):
            edges, s = every(16, m), np.empty(comb(16, m))
            edge_scores(theta, edges, 1., s)
            cut = np.quantile(s, .97)
            found = np.sort(np.asarray(above(theta, m, 1., cut)), axis=1)
            self.assertEqual(set(map(tuple, found)), set(map(tuple, edges[s > cut])))


class FitTests(unittest.TestCase):
    def test_maximizer(self):
        """SCALE and L-BFGS-B on every possible hyperedge reach the same maximizer."""
        graph = generate(60, (2, 3, 4), 5)
        start = spectral(60, graph.observed[2], 2, rng_for(5, 20))
        theta, beta, info = scale_fit(graph.observed, 60, start, exact_limit=0, ridge_z=1., ftol=1e-13, gtol=1e-7)
        self.assertTrue(info["converged"])
        full, details, _, _ = fit(graph, 5, method="full", ridge=1.)
        self.assertTrue(details["optimizer"]["converged"])
        for m in graph.observed:
            edges = every(60, m).astype(np.int32)
            p = 1 / (1 + np.exp(-beta[m] - scores(theta, edges, INNER)))
            q = full.predict(m, edges)
            self.assertLess(sqrt(((p - q)**2).sum() / (q**2).sum()), 2e-3)
            self.assertLess(abs(p.sum() / len(graph.observed[m]) - 1), 2e-3)

    def test_information(self):
        rng = np.random.default_rng(4)
        theta = np.c_[rng.normal(0, .5, 12), rng.normal(0, .6, (12, 2))]
        for m, b in ((2, -1.), (3, -4.), (4, -5.)):
            c, expected = 1 / sqrt(m * (m - 1)), np.zeros((12, 3, 3))
            for e in every(12, m):
                total = theta[e, 1:].sum(0)
                s = b + theta[e, 0].sum() + c / 2 * (total @ total - (theta[e, 1:]**2).sum())
                p = 1 / (1 + np.exp(-s))
                x = np.c_[np.ones(m), c * (total - theta[e, 1:])]
                expected[e] += p * (1 - p) * x[:, :, None] * x[:, None, :]
            np.testing.assert_allclose(full_information(theta, {m: b}), expected, atol=1e-3 * np.abs(expected).max())


class KernelTests(unittest.TestCase):
    def test_same_loss(self):
        """Bit for bit with rank two, for both models and weighted hyperedges."""
        rng = np.random.default_rng(6)
        for rank, target, weighted in ((2, INNER, False), (2, INNER, True), (2, DISTANCE, False), (2, DISTANCE, True),
                                       (4, INNER, False)):
            theta = rng.normal(0, .6, (15, rank + 1))
            for m in (2, 3, 5, 10):
                edges = every(15, m)[::1 + m].astype(np.int32)
                y, offset = rng.random(len(edges)) < .3, rng.normal(size=len(edges))
                weight = rng.exponential(size=len(edges)) if weighted else None
                gradients = np.zeros((2, *theta.shape))
                pairs = [f(theta, -1., edges, y, offset, weight, target, g)
                         for f, g in zip((fast_loss, layer_loss), gradients)]
                if rank == 2:
                    np.testing.assert_array_equal(*pairs)
                    np.testing.assert_array_equal(*gradients)
                np.testing.assert_allclose(*pairs, rtol=1e-12)
                np.testing.assert_allclose(*gradients, rtol=1e-9, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
