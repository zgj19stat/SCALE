import itertools
import math
import unittest
import numpy as np
from scipy.special import expit, logsumexp
from experiments.degree_model.minimum import minimum_fraction


class InformationMinimum(unittest.TestCase):
    def test_all_subsets(self):
        rng = np.random.default_rng(191)
        for m in (3, 4, 5):
            edges = np.array(list(itertools.combinations(range(11), m)))
            for budget, beta in ((0.4, -16.), (120., -3.), (650., 0.)):
                for pilot in [np.zeros(11), *rng.normal(size=(6, 11))]:
                    truth = rng.normal(size=11)
                    log_h = logsumexp(pilot[edges].sum(axis=1))
                    p = expit(beta + truth[edges].sum(axis=1))
                    lam = budget * (.2 / math.comb(11, m) + .8 * np.exp(pilot[edges].sum(axis=1)-log_h))
                    pi = -np.expm1(-lam)
                    expected = np.min(pi / (p + (1-p)*pi))
                    actual = minimum_fraction(pilot, truth, m, log_h, beta, budget, .2)
                    self.assertAlmostEqual(actual, expected, places=12)
