"""Optimizer checkpoints, evaluation, coverage and the one-step update on small deterministic inputs."""
from itertools import combinations
import json
from math import comb, sqrt
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from scale.evaluate import candidate_evaluation, coverage, evaluate
from scale.fit import fit, sample_batches
from scale.generate import Graph
from scale.likelihood import Estimate, INNER, one_step, optimize, projected_gradient_inf


def fixture(n=8):
    t = np.arange(n) * 1.3
    theta = np.column_stack((.2 * np.sin(2 * t), np.sin(t), np.cos(t)))
    theta -= theta.mean(axis=0)
    edges = {2: np.array([[0, 1], [0, 4], [1, 5], [2, 3], [2, 4], [3, 7], [5, 7], [6, 7]], np.int32),
             3: np.array([[0, 1, 5], [0, 2, 7], [1, 2, 4], [1, 3, 6], [2, 5, 6], [3, 4, 7]], np.int32)}
    return Graph(theta, {2: -1., 3: -2.}, {2: 8., 3: 6.}, edges, {}, INNER, None, None)


class InferenceTests(unittest.TestCase):
    def test_trajectory_matches_separate_caps_and_keeps_pilot(self):
        graph = fixture()
        reports = []
        with patch("scale.likelihood.minimize", wraps=minimize) as calls:
            estimate, details, _, _ = fit(graph, 71, method="full", steps=3, final_steps=2,
                                          stability=True, checkpoint_report=lambda *r: reports.append(r))
        self.assertEqual([c.kwargs["options"]["maxiter"] for c in calls.call_args_list], [3, 8])
        self.assertEqual(details["seconds"], details["checkpoint_seconds"]["2"])
        self.assertGreaterEqual(details["seconds"] + details["stability_seconds"],
                                details["checkpoint_seconds"]["8"])
        self.assertEqual(list(estimate.stability), [2, 4, 8])
        self.assertEqual([r[0] for r in reports], [2, 4, 8])
        for cap, seconds, metrics in reports:
            self.assertEqual(seconds, details["checkpoint_seconds"][str(cap)])
            point = estimate.stability[cap]
            self.assertEqual(metrics["iterations"], cap)
            self.assertEqual(metrics["objective"], point.optimizer["objective"])
            self.assertEqual(point.optimizer["checkpoint_source"],
                             "accepted_iterate" if cap < 8 else "solver_return")
        elapsed = 0.
        for cap, point in estimate.stability.items():
            gradients = []

            def independent_fit(*args, **kwargs):
                result = minimize(*args, **kwargs)
                lo, hi = np.array(kwargs["bounds"]).T
                gradients.append(np.linalg.norm(result.x - np.clip(result.x - result.jac, lo, hi), np.inf))
                return result

            with patch("scale.likelihood.minimize", side_effect=independent_fit):
                plain, row, _, _ = fit(graph, 71, method="full", steps=3, final_steps=cap)
            self.assertIsNone(plain.stability)
            self.assertEqual(details["pilots"], row["pilots"])
            np.testing.assert_array_equal(plain.theta, point.theta)
            self.assertEqual(plain.beta, point.beta)
            for key in ("iterations", "evaluations", "converged", "objective"):
                self.assertEqual(plain.optimizer[key], point.optimizer[key])
            self.assertGreaterEqual(point.optimizer["elapsed_seconds"], elapsed)
            self.assertAlmostEqual(point.optimizer["projected_gradient_inf"], gradients[-1])
            elapsed = point.optimizer["elapsed_seconds"]
        np.testing.assert_array_equal(estimate.theta, estimate.stability[2].theta)
        row = evaluate(graph, {"scale": estimate, "reference": plain}, 71)
        json.dumps([row, details], allow_nan=False)
        self.assertEqual(row["scale"]["rrmse"], row["scale"]["stability"]["2"]["rrmse"])
        self.assertEqual(row["reference"]["rrmse"], row["scale"]["stability"]["8"]["rrmse"])

    def test_early_stop_and_projected_norm(self):
        x = np.array([-1., 1., .9, .2])
        gradient = np.array([9., -8., -3., .04])
        self.assertAlmostEqual(projected_gradient_inf(x, gradient, [(-1., 1.)] * 4), .1)
        # A cycle on five vertices gives exactly half positive edges at every vertex.
        edges = np.array(list(combinations(range(5), 2)), np.int32)
        y = np.isin(edges[:, 1] - edges[:, 0], [1, 4])
        layers = {2: sample_batches(edges, y, np.zeros(10), None)}
        points = {}
        estimate = optimize(np.zeros((5, 3)), layers, {2: 5}, {2: 5}, checkpoint=points.__setitem__)
        self.assertEqual(list(points), [520, 1040, 2080])
        self.assertTrue(all(p is estimate for p in points.values()))
        self.assertTrue(estimate.optimizer["converged"])
        self.assertEqual(estimate.optimizer["iterations"], 0)
        self.assertEqual(estimate.optimizer["projected_gradient_inf"], 0.)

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
        checkpoints = Estimate(a.theta, a.beta, {}, stability={520: a, 1040: b, 2080: b})
        with patch("scale.evaluate.candidate_evaluation", wraps=candidate_evaluation) as stream:
            rows = evaluate(graph, {"fit": checkpoints, "other": b}, 92, count=35)
            self.assertEqual(stream.call_count, 3)
        self.assertEqual(rows["fit"]["rrmse9"], rows["fit"]["rrmse_by_order"]["9"])
        other = evaluate(graph, {"other": b}, 93, count=35)
        for m in graph.observed:
            d = rows["fit"]["evaluation_by_order"][str(m)]
            self.assertEqual((d["mode"], d["count"], d["batches"]), ("sampled", 35, 16))
            self.assertNotEqual(d["sample_sha256"], other["other"]["evaluation_by_order"][str(m)]["sample_sha256"])
            for point in [rows["other"], *rows["fit"]["stability"].values()]:
                check = point["evaluation_by_order"][str(m)]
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

    def test_singular_one_step(self):
        graph = fixture()
        estimate = Estimate(graph.truth.copy(), graph.beta, {})
        edges = np.array(list(combinations(range(7), 2)), np.int32)
        layers = {2: sample_batches(edges, np.zeros(len(edges), bool), np.zeros(len(edges)), None)}
        one, covariance = one_step(estimate, layers)
        self.assertEqual(one.information_issues["singular_information"], [7])
        self.assertTrue(np.isfinite(covariance[:7]).all())
        self.assertTrue(np.isnan(covariance[7]).all())
        np.testing.assert_array_equal(one.theta[7], estimate.theta[7])


if __name__ == "__main__":
    unittest.main()
