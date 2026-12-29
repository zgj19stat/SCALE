"""Tests of the sampling law, not fits."""

import unittest

import numpy as np
from scipy.special import logsumexp

from experiments.cscn_v2.run import MASK, CFG as SETTINGS
from experiments.real_data.design import proposal
from experiments.real_data.validation import domain, toy
from scale.generate import rng_for
from scale.likelihood import INNER, Estimate, scores
from scale.tensor import TensorEstimate

from experiments.cscn_v2.design import offset, sample


class TestPost(unittest.TestCase):
    def test_exhaustive(self):
        g = toy(True, n=9)
        cfg = dict(SETTINGS, grid=4, preliminary=2000)
        rng = np.random.default_rng(11)
        working = Estimate(rng.normal(0, 0.5, (18, 3)), {}, {})
        target = TensorEstimate(9, rng.normal(size=(18, 2)), np.zeros(4), {}, {})
        key = (2, 2)
        layer, rec = sample(g, key, MASK, "scale", working, target, cfg, 9)
        e = domain(9, key)
        q = proposal(9, key, "scale", working, dict(cfg, epsilon=0.0), rng_for(9, 21, *key))
        logw = logsumexp(np.log(q.xi)[:, None] + q.log_a[:, e].sum(2), axis=0)
        guide = np.exp(logw - logsumexp(logw))
        np.testing.assert_allclose(guide, q.probabilities(e), rtol=1e-11)
        h = np.minimum(
            1.0, np.exp(rec["log_C"] + target.log_odds(key, e) - scores(working.theta, e, INNER))
        )
        fold = MASK.fold(key, e)
        counts = np.bincount(MASK.fold(key, g.observed[key]), minlength=2)
        b = cfg["gamma"] * (1 + 2 * counts[1 - fold])
        eps = cfg["epsilon"]
        intensity = b * ((1 - eps) * guide * h / rec["design_acceptance"] + eps / len(e))
        pi = -np.expm1(-intensity)
        np.testing.assert_allclose(
            np.exp(-offset(np.log(guide), np.log(h), len(e), b, eps, rec["design_acceptance"])),
            pi,
            rtol=2e-12,
        )
        lookup = {tuple(k): v for k, v in zip(e, pi)}
        np.testing.assert_allclose(
            np.exp(-layer.offset), [lookup[tuple(k)] for k in layer.edges], rtol=2e-12
        )
        self.assertEqual(len(set(map(tuple, layer.edges))), len(layer.edges))
        self.assertEqual(layer.y.sum(), g.counts[key])
        self.assertTrue((pi >= -np.expm1(-b * eps / len(e))).all())

    def test_no_thinning_and_underflow(self):
        b = np.array([100.0, 200.0, 300.0])
        q = np.array([0.15, 0.35, 0.5])
        pi = np.exp(-offset(np.log(q), np.zeros(3), 3, b, 0.2, 1.0))
        np.testing.assert_allclose(pi, -np.expm1(-b * (0.2 / 3 + 0.8 * q)))
        tiny = np.exp(-offset(np.log(q), np.full(3, -3000.0), 10**40, b, 0.2, 0.01))
        np.testing.assert_allclose(tiny, b * 0.2 / 1e40, atol=0.0, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
