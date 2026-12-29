"""Checks of the designs and the likelihood against exact enumeration, sampling frequencies and finite differences.

The functions below return the quantities reported in the supplement; tests/check_implementation.py collects them.
"""
from itertools import combinations
from math import comb, sqrt
import unittest

import numpy as np
from scipy.optimize import check_grad
from scipy.optimize._numdiff import approx_derivative
from scipy.special import logsumexp

from scale.design import ProductProposal, Thinning, inclusion_probability, nodes
from scale.directed import DirectedProposal
from scale.domain import candidate_chunks, lex_rank, lex_unrank
from scale.likelihood import DISTANCE, HYPERBOLIC, INNER, TRIADIC, layer_loss, scores
from scale.weights import weight_loss

SEED = 20261211


def largest(actual, expected):
    return float(np.max(np.abs(actual - expected)))


def proposal_and_thinning_discrepancies():
    """Inclusion probabilities of the proposal and of the thinned design against enumeration on 12 vertices."""
    rng = np.random.default_rng(SEED)
    found = []
    for rank in (2, 3):
        theta = rng.normal(0, .5, (12, rank + 1))
        theta -= theta.mean(axis=0)
        for m in range(2, 6):
            edges = np.array(list(combinations(range(12), m)), np.int32)
            for h in sorted({max(2, m - 1), m}):
                proposal = ProductProposal(theta[:, 0], theta[:, 1:], m, rng, h=h)
                seeds = np.array(list(combinations(range(12), h)), np.int32)
                seed_log = logsumexp(np.log(proposal.xi)[:, None] + proposal.log_a[:, seeds].sum(axis=2), axis=0)
                np.testing.assert_allclose(proposal.log_H, logsumexp(seed_log), atol=1e-12)
                lookup = dict(zip(map(tuple, seeds), np.exp(seed_log - logsumexp(seed_log))))
                oracle = np.array([.2 / len(edges) + .8 * sum(lookup[s] for s in combinations(row, h))
                                   / comb(12 - h, m - h) for row in edges])
                q = proposal.probabilities(edges)
                found.append(largest(q, oracle))
                thinning = Thinning(proposal, lambda e: scores(theta, e, DISTANCE) - scores(theta, e, INNER), 20, rng)
                direct = 1 - np.exp(-thinning.B_m_raw * oracle * thinning.h_m(edges))
                found.append(largest(inclusion_probability(q, thinning.B_m_raw, thinning.h_m(edges)), direct))
    return found


def directed_discrepancies():
    """Inclusion probabilities of the directed recursion against enumeration on 12 vertices."""
    rng = np.random.default_rng(SEED)
    n = 12
    alpha_t, alpha_h = rng.normal(0, .3, (2, n))
    z_t, z_h = rng.normal(0, .4, (2, n, 2))
    found = []
    for m_t, m_h in [(1, 1), (2, 1), (1, 3), (2, 3)]:
        proposal = DirectedProposal(alpha_t, alpha_h, z_t, z_h, m_t, m_h, rng)
        edges = np.array([t + h for t in combinations(range(n), m_t)
                          for h in combinations([i + n for i in range(n) if i not in t], m_h)])
        log_weight = logsumexp(np.log(proposal.xi)[:, None] + proposal.log_a[:, edges].sum(axis=2), axis=0)
        oracle = .2 / len(edges) + .8 * np.exp(log_weight - logsumexp(log_weight))
        found.append(largest(proposal.probabilities(edges), oracle))
        found.append(largest(inclusion_probability(proposal.probabilities(edges), 30), 1 - np.exp(-30 * oracle)))
        draws = proposal.draw(rng, 1000)
        assert all(len(set(row % n)) == len(row) for row in draws)
    return found


def draw_frequency():
    """Pearson statistic of 200,000 proposal draws of triples from seven vertices, and its degrees of freedom."""
    rng = np.random.default_rng(SEED)
    theta = rng.normal(0, .35, (7, 3))
    edges = np.array(list(combinations(range(7), 3)), np.int32)
    proposal = ProductProposal(theta[:, 0], theta[:, 1:], 3, rng, epsilon=0.)
    draws = proposal.draw(rng, 200_000)
    observed = np.bincount(lex_rank(draws, 7, 3), minlength=len(edges))
    expected = len(draws) * proposal.probabilities(edges)
    return float(np.sum(np.square(observed - expected) / expected)), len(edges) - 1


def node_z():
    """Largest |z| of the Monte Carlo identity for W(e) with 10,000 Gaussian nodes."""
    rng = np.random.default_rng(SEED)
    z = rng.normal(0, .25, (7, 4))
    alpha = rng.normal(0, .25, 7)
    m = 3
    zeta, xi, _ = nodes(m, 4, rng, count=10_000)
    c_m = 1 / sqrt(4 * comb(m, 2))
    edges = np.array(list(combinations(range(7), m)), np.int32)
    log_a = alpha - c_m / 2 * np.square(z).sum(1) + zeta @ z.T
    weight = np.exp(log_a[:, edges].sum(2))
    expected = np.exp(scores(np.column_stack((alpha, z)), edges, INNER))
    return float(np.max(np.abs((xi @ weight - expected) / (weight.std(axis=0, ddof=1) / sqrt(len(xi))))))


def gradient_errors():
    """Largest coordinate difference between analytic and centered finite-difference gradients, per score."""
    rng = np.random.default_rng(SEED)
    n = 8
    theta = rng.normal(0, .8, (n, 3))
    theta -= theta.mean(0)
    edges = np.asarray(list(combinations(range(n), 4)), dtype=np.int32)
    y, offset = rng.random(len(edges)) < .6, rng.normal(0, 2, len(edges))
    found = {}
    for target in (INNER, DISTANCE, TRIADIC, HYPERBOLIC):
        for weight in (None, np.where(y, 1., 2.)):
            def evaluate(vector):
                x, beta = vector[:-1].reshape(n, 3), vector[-1]
                gradient = np.zeros_like(x)
                loss, derivative = layer_loss(x, beta, edges, y, offset, weight, target, gradient)
                return loss, np.r_[gradient.ravel(), derivative]
            point = np.r_[theta.ravel(), -2.]
            finite = approx_derivative(lambda x: evaluate(x)[0], point, method="3-point").ravel()
            error = float(np.max(np.abs(finite - evaluate(point)[1])))
            found[target] = max(found.get(target, 0.), error)
    return found


class DesignTests(unittest.TestCase):
    def test_enumeration(self):
        for m in range(2, 6):
            edges = np.array(list(combinations(range(12), m)), np.int32)
            np.testing.assert_array_equal(np.vstack(list(candidate_chunks(12, m, 37))), edges)
            np.testing.assert_array_equal(lex_rank(edges, 12, m), np.arange(len(edges)))
            np.testing.assert_array_equal(lex_unrank(np.arange(len(edges)), 12, m), edges)

    def test_inclusion_and_thinning(self):
        self.assertLess(max(proposal_and_thinning_discrepancies()), 1e-10)

    def test_directed(self):
        self.assertLess(max(directed_discrepancies()), 1e-10)

    def test_draw_frequency(self):
        from scipy.stats import chi2
        statistic, df = draw_frequency()
        self.assertLess(statistic, chi2.ppf(.999, df))

    def test_monte_carlo_nodes(self):
        self.assertLess(node_z(), 4.)


class LikelihoodTests(unittest.TestCase):
    def test_gradient(self):
        self.assertLess(max(gradient_errors().values()), 1e-7)

    def test_weight_gradient(self):
        rng = np.random.default_rng(731)
        edges = np.asarray(list(combinations(range(6), 3)), np.int32)
        weights = 1 + rng.poisson(1, len(edges))

        def criterion(x):
            gradient = np.zeros(len(x) - 1)
            loss, slope = weight_loss(x[:-1], x[-1], edges, weights, gradient)
            return loss, np.r_[gradient, slope]

        error = check_grad(lambda x: criterion(x)[0], lambda x: criterion(x)[1], rng.normal(0, .3, 7))
        self.assertLess(error, 3e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
