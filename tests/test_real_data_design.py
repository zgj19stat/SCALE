import unittest
from dataclasses import replace

import numpy as np

from experiments.real_data.design import (
    budgets,
    calibration,
    compute_offset,
    sample_crossfit,
)
from experiments.real_data.fit import fit_real
from experiments.real_data.split import Masks, partition
from experiments.real_data.validation import check_design, config, domain, toy
from scale.tensor import risk_size


class DesignTests(unittest.TestCase):
    def test_exhaustive_mixture_and_thinning(self):
        for key in [4, (2, 3)]:
            self.assertLess(max(check_design(key).values()), 1e-10)

    def test_extreme_offset(self):
        out = compute_offset(
            np.array([1e-40, 1.0, 0.05]), np.array([1.0, 1e6, 3.0]), np.array([-900.0, 0.0, 0.0])
        )
        np.testing.assert_allclose(out, [900 + 40 * np.log(10), 0.0, -np.log(-np.expm1(-0.15))])
        with self.assertRaises(ArithmeticError):
            compute_offset(np.array([0.0]), np.ones(1), np.zeros(1))

    def test_opposite_fold_budget(self):
        train = toy(False)
        masks = Masks(111, 112, 0.1)
        e = train.observed[2]
        a, mu, b = budgets(2, e, masks, 4)
        np.testing.assert_allclose(mu, 2 * a[::-1] / 0.9)
        np.testing.assert_allclose(b, 4 * (1 + mu))
        fold = masks.fold(2, e)[0]
        self.assertEqual(budgets(2, e[1:], masks, 4)[2][fold], b[fold])
        np.testing.assert_array_equal(budgets(2, e[:0], masks, 4)[2], [4, 4])

    def test_masked_offset_and_training_positives(self):
        masks = Masks(52, 31, 0.2)
        for directed in (False, True):
            g, test = partition(toy(directed), masks)
            for k in g.keys:
                layer, r = sample_crossfit(g, k, masks, "uniform", None, None, config(), 123)
                self.assertFalse(masks.test(k, layer.edges).any())
                np.testing.assert_array_equal(layer.edges[layer.y], g.observed[k])
                self.assertEqual(len(np.unique(layer.edges, axis=0)), len(layer.edges))
                folds = masks.fold(k, layer.edges)
                raw = np.array(r["raw"])[folds]
                np.testing.assert_allclose(layer.offset, -np.log(-np.expm1(-raw / risk_size(g.n, k))))
                if len(test[k]):
                    bad = replace(g, observed={k: test[k]})
                    with self.assertRaises(ValueError):
                        sample_crossfit(bad, k, masks, "uniform", None, None, config(), 123)

    def test_fallback_and_nonfallback(self):
        class Fixed:
            def draw(self, rng, n):
                return np.arange(n)

        def skew(rows):
            return np.where(rows < 2, 0.0, -50.0)

        c, h, pre = calibration(Fixed(), skew, None, 100, 0.1)
        self.assertIsNone(c)
        self.assertEqual(h, 1.0)
        self.assertAlmostEqual(pre, 0.02)
        c, h, pre = calibration(Fixed(), skew, None, 100, 0.0)
        self.assertIsNotNone(c)
        self.assertAlmostEqual(h, 0.02)

    def test_mask_is_independent_of_input_order(self):
        e = domain(12, (2, 2))
        m = Masks(1, 2, 0.1)
        np.testing.assert_equal(m.test((2, 2), e)[::-1], m.test((2, 2), e[::-1]))
        self.assertTrue(0.075 < m.test((2, 2), e).mean() < 0.125)
        self.assertTrue(0.46 < m.fold((2, 2), e).mean() < 0.54)

    def test_test_label_isolation_and_same_order_freeze(self):
        g = toy(True)
        mask = Masks(601, 603, 0.25)
        train, test = partition(g, mask)
        alt = replace(g, observed={k: g.observed[k] for k in g.keys if k in test})
        edited = dict(alt.observed)
        k = next(k for k in test if len(test[k]))
        edited[k] = train.observed[k]
        train2, _ = partition(replace(alt, observed=edited), mask)
        cfg = dict(
            config(),
            grid=3,
            preliminary=125,
            initial_steps=8,
            refit_steps=3,
            final_steps=12,
            min_accept=0.0,
        )
        e1, d1, l1 = fit_real(train, mask, "scale", cfg, 511, 513, paired=True)
        e2, d2, l2 = fit_real(train2, mask, "scale", cfg, 511, 513, paired=True, reverse=True)
        self.assertEqual(d1["pilots"][1]["keys"], ["1_1", "1_2", "2_1"])
        self.assertTrue(all(r["log_C"] is not None for r in d1["layers"][1:]))
        np.testing.assert_array_equal(e1.w, e2.w)
        for k in l1:
            np.testing.assert_array_equal(l1[k].edges, l2[k].edges)
            np.testing.assert_array_equal(l1[k].offset, l2[k].offset)
            self.assertFalse(mask.test(k, l1[k].edges).any())
