"""Evaluation and coverage on small deterministic inputs."""
from itertools import combinations
from math import comb, sqrt
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from scale.evaluate import candidate_evaluation, coverage, evaluate
from scale.generate import Graph
from scale.likelihood import Estimate, INNER


def fixture(n=8):
    t = np.arange(n) * 1.3
    theta = np.column_stack((.2 * np.sin(2 * t), np.sin(t), np.cos(t)))
    theta -= theta.mean(axis=0)
    edges = {2: np.array([[0, 1], [0, 4], [1, 5], [2, 3], [2, 4], [3, 7], [5, 7], [6, 7]], np.int32),
             3: np.array([[0, 1, 5], [0, 2, 7], [1, 2, 4], [1, 3, 6], [2, 5, 6], [3, 4, 7]], np.int32)}
    return Graph(theta, {2: -1., 3: -2.}, {2: 8., 3: 6.}, edges, {}, INNER, None, None)


class InferenceTests(unittest.TestCase):
    def test_enumeration(self):
        graph = fixture()
        truth = Estimate(graph.truth, graph.beta, {})
        alt = Estimate(.6 * graph.truth, graph.beta, {})
        rows = evaluate(graph, {"truth": truth, "alt": alt}, 8, count=1)
        self.assertEqual(rows["truth"]["rrmse"], 0.)
        summed = np.zeros(2)
        for m in graph.observed:
            d = rows["alt"]["evaluation_by_order"][str(m)]
            self.assertEqual((d["mode"], d["count"], d["batches"]), ("exact", comb(8, m), 0))
            self.assertIsNone(d["rrmse_batch_cv"])
            self.assertIsNone(rows["truth"]["evaluation_by_order"][str(m)]["numerator"]["ess"])
            edges = np.array(list(combinations(range(8), m)), np.int32)
            p = graph.predict(m, edges)
            a, b = ((alt.predict(m, edges) - p)**2).sum(), (p**2).sum()
            summed += a, b
            self.assertAlmostEqual(rows["alt"]["rrmse_by_order"][str(m)], sqrt(a / b))
        self.assertAlmostEqual(rows["alt"]["rrmse"], sqrt(summed[0] / summed[1]))

    def test_shared_stream_and_contribution_diagnostics(self):
        graph = fixture(201)
        graph.observed[9] = np.arange(9, dtype=np.int32)[None, :]
        graph.beta[9] = -30.
        graph.expected[9] = 1.
        a = Estimate(.9 * graph.truth, graph.beta, {})
        b = Estimate(.6 * graph.truth, graph.beta, {})
        with patch("scale.evaluate.candidate_evaluation", wraps=candidate_evaluation) as stream:
            rows = evaluate(graph, {"fit": a, "other": b}, 92, count=35)
            self.assertEqual(stream.call_count, len(graph.observed))
        self.assertEqual(rows["fit"]["rrmse9"], rows["fit"]["rrmse_by_order"]["9"])
        other = evaluate(graph, {"other": b}, 93, count=35)
        for m in graph.observed:
            d = rows["fit"]["evaluation_by_order"][str(m)]
            self.assertEqual((d["mode"], d["count"], d["batches"]), ("sampled", 35, 16))
            self.assertNotEqual(d["sample_sha256"], other["other"]["evaluation_by_order"][str(m)]["sample_sha256"])
            check = rows["other"]["evaluation_by_order"][str(m)]
            self.assertEqual(d["sample_sha256"], check["sample_sha256"])
            self.assertEqual(d["denominator"], check["denominator"])
            batches = list(candidate_evaluation(graph, m, 92, count=35))
            p = [graph.predict(m, e) for e, _ in batches]
            numerator = [w * (a.predict(m, e) - t)**2 for (e, w), t in zip(batches, p)]
            denominator = [w * t**2 for (_, w), t in zip(batches, p)]
            for key, contributions in (("numerator", numerator), ("denominator", denominator)):
                v = np.concatenate(contributions)
                means = np.array([c.mean() for c in contributions])
                np.testing.assert_allclose(
                    [d[key][k] for k in ("total", "ess", "max_share", "batch_cv")],
                    [sum(v), sum(v)**2 / sum(v**2), max(v) / sum(v), means.std(ddof=1) / means.mean()])
            ratios = np.array([sqrt(sum(x) / sum(y)) for x, y in zip(numerator, denominator)])
            self.assertAlmostEqual(d["rrmse_batch_cv"], ratios.std(ddof=1) / ratios.mean())

    def test_directed_order_keys_and_probability_denominator(self):
        theta = fixture(402).truth
        key = (2, 1)
        graph = Graph(theta, {key: -4.}, {key: 1.}, {key: np.array([[0, 1, 210]], np.int32)},
                      {}, INNER, None, None)
        a = Estimate(.8 * theta, graph.beta, {})
        b = Estimate(.6 * theta, graph.beta, {})
        rows = evaluate(graph, {"a": a, "b": b}, 92, count=37)
        entries = [v["evaluation_by_order"]["(2, 1)"] for v in rows.values()]
        self.assertEqual(entries[0]["denominator"], entries[1]["denominator"])
        self.assertGreater(entries[0]["denominator"]["total"], 0.)
        self.assertEqual(entries[0]["sample_sha256"], entries[1]["sample_sha256"])
        self.assertEqual(entries[0]["count"], 37)

    def test_rotated_intervals_and_member_blocks(self):
        graph = fixture()
        rotation = np.array([[0., -1.], [1., 0.]])
        theta = graph.truth.copy()
        theta[:, 1:] = theta[:, 1:] @ rotation
        estimate = Estimate(theta, graph.beta, {})
        covariance = np.tile(np.diag([.01, .04, .09]), (8, 1, 1))
        edges = graph.observed[3]
        result = coverage(graph, estimate, covariance, np.arange(8), {3: edges})
        np.testing.assert_allclose(result["theta_length"][0], 3.92 * np.array([.1, .3, .2]))
        np.testing.assert_array_equal(result["theta_covered"], 1.)
        for edge, width in zip(edges, result["edges"][3]["length"]):
            eta = graph.beta[3] + theta[edge, 0].sum() + sum(
                theta[i, 1:] @ theta[j, 1:] for i, j in combinations(edge, 2)) / sqrt(6)
            variance = 0.
            for i in edge:
                g = np.r_[1., theta[edge[edge != i], 1:].sum(0) / sqrt(6)]
                variance += g @ covariance[i] @ g
            half = 1.96 * sqrt(variance)
            self.assertAlmostEqual(width, expit(eta + half) - expit(eta - half))

    def test_saturated_probability_and_invalid_block(self):
        graph = fixture()
        graph.beta[2] = 50.
        estimate = Estimate(graph.truth.copy(), {2: 52.}, {})
        covariance = np.tile(.001 * np.eye(3), (8, 1, 1))
        covariance[1, 2, 2] = 0.
        covariance[2, 0, 0] = np.nan
        edges = np.array([[0, 1], [0, 2], [0, 3]], np.int32)
        result = coverage(graph, estimate, covariance, np.arange(8), {2: edges})
        self.assertEqual(result["invalid_covariance_vertices"], [1, 2])
        self.assertTrue(np.isnan(result["theta_covered"][[1, 2]]).all())
        values = result["edges"][2]
        self.assertEqual(values["invalid_indices"], [0, 1])
        self.assertTrue(np.isnan(values["length"][:2]).all())
        self.assertTrue(np.isnan(values["covered"][:2]).all())
        self.assertEqual(values["covered"][2], 0.)
        self.assertGreater(values["length"][2], 0.)
        self.assertLess(values["length"][2], 1e-19)


if __name__ == "__main__":
    unittest.main()
