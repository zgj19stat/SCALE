"""The recursive sampler of the CINE design has the law of the enumerated design."""
import unittest

import numpy as np

from scale.design import CINEProposal, CINESampler, interaction_scale


class CINESamplerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.alpha, self.z = rng.normal(0, .5, 30), rng.normal(0, 1.8, (30, 2))
        self.edges = {m: np.sort([rng.choice(30, m, replace=False) for _ in range(500)], axis=1) for m in (3, 4, 5)}

    def test_probabilities(self):
        for m, edges in self.edges.items():
            fast, exact = CINESampler(self.alpha, self.z, m), CINEProposal(self.alpha, self.z, m)
            self.assertAlmostEqual(fast.log_H, exact.log_H, places=9)
            np.testing.assert_allclose(fast.probabilities(edges), exact.probabilities(edges), rtol=1e-9)

    def test_draws(self):
        """Inclusion frequencies of the vertices in 200,000 draws against the enumerated probabilities."""
        from itertools import combinations
        m = 3
        sampler = CINESampler(self.alpha, self.z, m)
        everything = np.array(list(combinations(range(30), m)))
        probability = sampler.probabilities(everything)
        self.assertAlmostEqual(probability.sum(), 1, places=9)
        expected = np.bincount(everything.ravel(), np.repeat(probability, m), 30)
        draws = sampler.draw(np.random.default_rng(2), 200_000)
        observed = np.bincount(np.asarray(draws).ravel(), minlength=30) / len(draws)
        self.assertLess(np.abs((observed - expected) / np.sqrt(expected * (1 - expected) / len(draws))).max(), 4.5)

    def test_coefficient(self):
        c_m = interaction_scale(4, 2)
        self.assertEqual(CINESampler(self.alpha, self.z, 4, coefficient=c_m).c_m, c_m)
        self.assertAlmostEqual(CINESampler(self.alpha, self.z, 4).c_m / c_m, 2)


if __name__ == "__main__":
    unittest.main()
