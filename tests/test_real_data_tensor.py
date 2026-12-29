import unittest

import numpy as np
from scipy.special import expit

from experiments.real_data.design import Layer
from experiments.real_data.validation import check_kernel
from scale.tensor import (
    Objective,
    TensorEstimate,
    log_odds,
    tensor_layer_loss,
    tensor_scores,
)


class TensorTests(unittest.TestCase):
    def test_loss_and_gradient_including_maximum_orders(self):
        for keys in ([2, 3, 4, 9], [(1, 1), (3, 1), (1, 3), (5, 5)]):
            r = check_kernel(keys)
            self.assertLess(r["score"], 1e-11)
            self.assertLess(r["loss"], 1e-9)
            self.assertLess(r["gradient"], 1e-5)

    def test_zero_products(self):
        w = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 5.0]])
        grad = np.zeros_like(w)
        tensor_layer_loss(w, 0.0, np.array([[0, 1, 2]], np.int32), np.array([True]), np.zeros(1), grad)
        np.testing.assert_allclose(grad[:, 1], 0.0)
        self.assertAlmostEqual(grad[0, 0], -0.5 * 3 / np.sqrt(3))
        np.testing.assert_allclose(grad[1:, 0], 0.0)

    def test_saturated_logits(self):
        f = np.array([-1e3, 1e3, 0.0, -2.0])
        for b in [-1e3, 0.0, 1e3]:
            eta = log_odds(b, f)
            self.assertTrue(np.isfinite(eta).all())
            np.testing.assert_allclose(expit(eta), expit(b) * expit(f), atol=1e-14)
        self.assertAlmostEqual(log_odds(1000.0, 1000.0), 1000.0 - np.log(2.0))

    def test_roles_and_permutation(self):
        w = np.arange(1.0, 17.0).reshape(8, 2)
        e = np.array([[0, 1, 6, 7]], np.int32)
        np.testing.assert_allclose(tensor_scores(w, e), tensor_scores(w, e[:, [1, 0, 3, 2]]))
        v = np.vstack((w[4:], w[:4]))
        np.testing.assert_allclose(tensor_scores(w, e), tensor_scores(v, np.array([[2, 3, 4, 5]])))
        self.assertFalse(np.allclose(tensor_scores(w, e), tensor_scores(w, np.array([[2, 3, 4, 5]]))))

    def test_penalty_once_and_no_implicit_centering(self):
        w = np.arange(8.0).reshape(4, 2) / 10
        e = np.array([[0, 1], [2, 3]], np.int32)
        layer = Layer(e, np.array([True, False]), np.array([2.0, 1.0]))
        single = Objective(4, w.shape, {2: layer}, 0.3, 0.5)
        x = single.start(w, {2: 1}, 1.0)
        x[-1] = 0.2
        x[-2] = 0.4
        base = Objective(4, w.shape, {2: layer}, 0.0, 0.0)
        double = Objective(4, w.shape, {2: lambda: list(layer()) * 2}, 0.3, 0.5)
        v, g = single(x)
        b, h = base(x)
        self.assertAlmostEqual(double(x)[0] - v, b)
        self.assertAlmostEqual(v - b, 0.15 * (w * w).sum() + 0.25 * (0.4**2 + 0.2**2))
        np.testing.assert_allclose((g - h)[:8], 0.3 * w.ravel(), atol=1e-13)

    def test_unseen_layer_extrapolates_without_response(self):
        w = np.ones((10, 2))
        est = TensorEstimate(10, w, np.array([1.0, 0.1]), {2: 3.0}, {})
        self.assertAlmostEqual(est.intercept(3), 1 + 0.1 * np.log(3.0) - np.log(120))
        e = np.array([[0, 1, 2]], np.int32)
        np.testing.assert_allclose(expit(est.log_odds(3, e)), est.predict(3, e))
