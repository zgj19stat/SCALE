"""The data analysis: enumerated likelihoods, held-out losses, contacts, hubs, communities and labels on small examples."""
from itertools import combinations
import unittest

import numpy as np
from scipy.special import expit

from experiments.cscn import graphs
from experiments.cscn.citation_fit import normalizer
from experiments.cscn.coauthor_fit import sums
from experiments.cscn.communities import consensus, links, ordered
from experiments.cscn.corpus import h_index
from experiments.cscn.maps import robust
from experiments.cscn.nested import moments, restrict
from experiments.cscn.shared import contacts
from experiments.cscn.small import EnumeratedCitations, EnumeratedTeams
from experiments.cscn.themes import match, name, topics, verify
from scale import difference_tensor as T
from scale.likelihood import INNER, scores

N = 9


def every(m):
    return np.array(list(combinations(range(N), m)), np.int32)


def citations(a, b):
    return np.array([t + tuple(N + j for j in h) for t in combinations(range(N), a)
                     for h in combinations([i for i in range(N) if i not in t], b)], np.int32)


def slope(function, x, e):
    return (function(x + e)[0] - function(x - e)[0]) / 2e-5


class LikelihoodTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_enumerated_teams(self):
        observed = {m: every(m)[self.rng.choice(len(every(m)), 5, replace=False)] for m in (2, 3, 4)}
        x = np.r_[self.rng.normal(0, .6, 3 * N), -1., -2., -3.]
        th = x[:3 * N].reshape(N, 3)
        expected = .5 * np.square(th).sum()
        for m, beta in zip((2, 3, 4), x[3 * N:]):
            expected += np.logaddexp(0, beta + scores(th, every(m), INNER)).sum()
            expected -= (beta + scores(th, observed[m], INNER)).sum()
        function = EnumeratedTeams(N, observed)
        value, gradient = function(x)
        self.assertAlmostEqual(value, expected, places=9)
        for i in (0, 4, 13, 26, 27, 29):
            self.assertAlmostEqual(gradient[i], slope(function, x, 1e-5 * np.eye(len(x))[i]), places=5)

    def test_enumerated_citations(self):
        keys = [(1, 1), (1, 2), (2, 1), (2, 2)]
        observed = {k: citations(*k)[self.rng.choice(len(citations(*k)), 6, replace=False)] for k in keys}
        function = EnumeratedCitations(N, observed)
        x = np.r_[np.abs(self.rng.normal(.4, .4, 4 * N)), -2., self.rng.normal(0, .3, function.base.xmat.shape[1] - 1 + 4)]
        w, beta, d = function.base.unpack(x)
        b = function.base.xmat @ beta + d - function.base.log_n
        expected = .5 * (np.square(w).sum() + np.square(beta[1:]).sum() + np.square(d).sum())

        def probability(k, E, i):
            return expit(b[i]) * expit(np.prod(w[E], axis=1).sum(1) / sum(k)**.5)

        for i, k in enumerate(function.base.keys):
            p, q = probability(k, citations(*k), i), probability(k, observed[k], i)
            expected += -np.log1p(-p).sum() - np.log(q / (1 - q)).sum()
        value, gradient = function(x)
        self.assertAlmostEqual(value, expected, places=8)
        for i in (0, 11, 20, 35, 36, 38, 41):
            self.assertAlmostEqual(gradient[i], slope(function, x, 1e-5 * np.eye(len(x))[i]), places=5)

    def test_sum_over_possible_teams(self):
        n = 40
        th = self.rng.normal(0, .7, (n, 3))
        for m, count in ((2, 8.), (3, 12.)):
            eta = scores(th, np.array(list(combinations(range(n), m)), np.int32), INNER)
            beta, total = sums(th, m, count)
            self.assertAlmostEqual(expit(beta + eta).sum() / count, 1., places=4)
            self.assertAlmostEqual(total / np.logaddexp(0, beta + eta).sum(), 1., places=4)
            self.assertAlmostEqual(sums(th, m, count, beta - 1.)[1] / np.logaddexp(0, eta + beta - 1.).sum(), 1., places=4)

    def test_citation_sums(self):
        w = np.abs(self.rng.normal(.5, .4, (2 * N, 2)))
        found = moments(w[:N], w[N:])
        observed = {k: citations(*k)[:4] for k in ((1, 1), (1, 2), (2, 1), (2, 2))}
        b = np.array([-3., -3.5, -3.5, -4.])
        total, error = normalizer(N, w, b, observed, 400., 3, T.Mellin())
        for i, k in enumerate(sorted(observed)):
            p = expit(np.prod(w[citations(*k)], axis=1).sum(1) / sum(k)**.5)
            np.testing.assert_allclose(found[i], [(p**q).sum() for q in range(1, 5)], rtol=1e-10)
            exact = -np.log1p(-expit(b[i]) * p).sum()
            self.assertLess(abs(total[i] - exact), 5 * error[i] + 1e-9)


class SplitTests(unittest.TestCase):
    def test_hash(self):
        E = every(4)
        mask = graphs.Mask(4101)
        np.testing.assert_array_equal(mask.test(4, E), np.r_[mask.test(4, E[:50]), mask.test(4, E[50:])])
        big = np.random.default_rng(1).integers(0, 30000, (200000, 3)).astype(np.int32)
        for key in (3, (1, 2)):
            self.assertAlmostEqual(mask.test(key, big).mean(), graphs.HELD, places=2)
        both = (mask.test(3, big) & graphs.Mask(4103).test(3, big)).mean()
        self.assertAlmostEqual(both, graphs.HELD**2, places=2)


class NetworkTests(unittest.TestCase):
    def test_contacts(self):
        g = graphs.Hypergraph(tuple("abcde"), False, {2: np.array([[0, 1]]), 3: np.array([[1, 2, 3]])})
        np.testing.assert_array_equal(contacts(g, 2).toarray(), np.eye(5)[[1, 0]].tolist() + [[0] * 5] * 3)
        np.testing.assert_array_equal(contacts(g, 3).toarray().sum(1), [1, 3, 2, 2, 0])
        self.assertEqual(contacts(g, 3, np.array([0, 1, 2])).nnz, 2)
        d = graphs.Hypergraph(tuple("abc"), True, {(1, 1): np.array([[0, 4]]), (2, 1): np.array([[0, 1, 5]])})
        np.testing.assert_array_equal(contacts(d, 2).toarray(), [[0, 1, 1], [0, 0, 1], [0, 0, 0]])

    def test_restriction(self):
        d = {(1, 1): np.array([[0, 6], [2, 8]]), (1, 2): np.array([[2, 5, 8]]), (3, 1): np.array([[0, 2, 3, 6]])}
        small = restrict(d, np.array([0, 2, 3]), 5, 2)
        self.assertEqual({k: v.tolist() for k, v in small.items()}, {(1, 1): [[1, 5]], (1, 2): [[1, 3, 5]]})

    def test_hub_deletion(self):
        self.assertEqual(robust({}), (0, 0))
        self.assertEqual(robust({"one": {1, 2, 3}}), (3, 0))
        self.assertEqual(robust({"a": {1, 2, 3}, "b": {2, 3, 4}, "c": {5, 6}}), (6, 4))
        # Deleting the paper with the most contacts need not give the minimum.
        self.assertEqual(robust({"a": {1, 2, 3}, "b": {2, 3}, "c": {4, 5}}), (5, 3))

    def test_consensus(self):
        blocks = [list(c) for s in (0, 8) for c in combinations(range(s, s + 8), 2)]
        g = graphs.Hypergraph(tuple(range(17)), False, {2: np.array(sorted(blocks + [[0, 8]]))})
        part, _, _ = consensus(links(g), 0, 10, 1.)
        member = ordered(part, np.arange(17) < 16)
        self.assertEqual(member[16], 0)
        self.assertEqual(sorted(len(set(member[s:s + 8])) for s in (0, 8)), [1, 1])
        self.assertNotEqual(member[0], member[8])

    def test_h_index(self):
        self.assertEqual([h_index(x) for x in ([], [0, 0], [5], [3, 3, 3], [9, 4, 4, 1])], [0, 0, 1, 3, 3])


class LabelTests(unittest.TestCase):
    def test_titles(self):
        self.assertEqual(match("Gene–environment interactions in L\u00e9vy processes", ["genomics", "environment"]), ["environment", "gene"])
        self.assertEqual(match("Functional MRI data", ["functional"]), [])
        self.assertEqual(match("Functional data and mean curves", ["functional"]), ["curves", "functional"])

    def test_names(self):
        self.assertEqual(name(["survey", "ecology"]), "Survey sampling & ecology")
        self.assertEqual(name(topics("Z", 4)), "Genomics")

    def test_records(self):
        verify(graphs.RESULTS)


if __name__ == "__main__":
    unittest.main()
