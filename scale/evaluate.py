"""Shared candidate evaluation, coverage summaries, and alignment."""
from hashlib import sha256
from math import comb, sqrt

import numpy as np
from scipy.special import log_expit

from scale.sampling import UniformEdges
from scale.design import ProductProposal, interaction_scale
from scale.directed import DirectedProposal
from scale.domain import candidate_chunks
from scale.generate import rng_for
from scale.likelihood import HYPERBOLIC, INNER, scores


def alignment(estimated, truth):
    u, _, vt = np.linalg.svd(estimated.T @ truth, full_matrices=False)
    return u @ vt


def truth_proposal(graph, key, seed):
    truth = graph.truth
    rng = rng_for(seed, 30, *(key if isinstance(key, tuple) else (key,)))
    if isinstance(key, tuple):
        n = len(truth) // 2
        return DirectedProposal(truth[:n, 0], truth[n:, 0], truth[:n, 1:], truth[n:, 1:],
                                *key, rng)
    # Fritz et al.'s distance score is not a positive Gaussian mixture.
    # The product-form working proposal still supplies exact importance weights.
    return ProductProposal(truth[:, 0], truth[:, 1:], key, rng)


def candidate_evaluation(graph, key, seed, count, *, balanced=True):
    truth = graph.truth
    if len(truth) <= 200 and not isinstance(key, tuple):
        for edges in candidate_chunks(len(truth), key):
            yield edges, 1.
        return
    if count <= 0:
        raise ValueError("Evaluation requires at least one candidate")
    proposal = truth_proposal(graph, key, seed)
    rng = rng_for(seed, 31, *(key if isinstance(key, tuple) else (key,)))
    # Draw whole mixtures independently. Splitting a draw by row would split its
    # sorted mixture components. Keep the original stream for CV target selection.
    batches = max(min(count, 16), (count + 65_535) // 65_536)
    base, extra = divmod(count, batches)
    sizes = (base + (k < extra) for k in range(batches)) if balanced else (
        min(65_536, count - k) for k in range(0, count, 65_536))
    for size in sizes:
        edges = proposal.draw(rng, size)
        yield edges, 1. / (count * proposal.probabilities(edges))


def _batch_cv(values):
    if len(values) < 2 or not np.all(np.isfinite(values)) or np.mean(values) == 0:
        return None
    return float(np.std(values, ddof=1) / np.mean(values))


class _Contributions:
    """Diagnostics for the actual nonnegative summands, not just the weights."""

    def __init__(self):
        self.total = self.squares = self.maximum = 0.
        self.batch_means = []

    def add(self, values, sampled):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ArithmeticError("Invalid importance contribution")
        batch = float(values.sum())
        self.total += batch
        self.squares += float(np.dot(values, values))
        self.maximum = max(self.maximum, float(values.max()))
        if sampled:
            self.batch_means.append(batch / len(values))

    def summary(self):
        return dict(total=self.total,
                    ess=self.total**2 / self.squares if self.squares else None,
                    max_share=self.maximum / self.total if self.total else None,
                    batch_cv=_batch_cv(self.batch_means))


def _evaluate_points(graph, estimates, seed, count, *, precision=False):
    diagnostics = {name: {} for name in estimates}
    for key in graph.observed:
        sampled = len(graph.truth) > 200 or isinstance(key, tuple)
        numerators = {name: _Contributions() for name in estimates}
        denominator = _Contributions()
        sample_hash = sha256()
        seen = 0
        census = None
        if precision and sampled and key >= 3:
            from scale.census import Census
            census = Census(graph, estimates, key, count)
            baseline = {name: _Contributions() for name in estimates}
            residual = {name: _Contributions() for name in estimates}
            sampled_inside = 0
        for edges, w in candidate_evaluation(graph, key, seed, count):
            seen += len(edges)
            sample_hash.update(np.ascontiguousarray(edges, dtype="<i4"))
            if sampled:
                if not np.all(np.isfinite(w)) or np.any(w <= 0):
                    raise ArithmeticError("Invalid evaluation weights")
                sample_hash.update(np.ascontiguousarray(w, dtype="<f8"))
            p = graph.predict(key, edges)
            denominator.add(w * np.square(p), sampled)
            if census is not None:
                inside = census.contains(edges)
                sampled_inside += int(inside.sum())
            for name, estimate in estimates.items():
                values = w * np.square(estimate.predict(key, edges) - p)
                if census is not None:
                    baseline[name].add(values, True)
                    values[inside] = 0.
                    residual[name].add(values, True)
                    values += census.exact[name] / count
                numerators[name].add(values, sampled)
        if seen != (count if sampled else comb(len(graph.truth), key)) or denominator.total <= 0:
            raise ArithmeticError("Incomplete evaluation domain or zero probability denominator")
        common = dict(mode="sampled" if sampled else "exact", count=seen,
                      sample_sha256=sample_hash.hexdigest(), denominator=denominator.summary(),
                      batches=len(denominator.batch_means))
        for name, numerator in numerators.items():
            ratios = [sqrt(a / b) if b > 0 else np.nan
                      for a, b in zip(numerator.batch_means, denominator.batch_means)]
            diagnostics[name][str(key)] = dict(common, numerator=numerator.summary(),
                                               rrmse_batch_cv=_batch_cv(ratios))
            if census is not None:
                raw = baseline[name]
                raw_ratios = [sqrt(a / b) if b > 0 else np.nan
                              for a, b in zip(raw.batch_means, denominator.batch_means)]
                diagnostics[name][str(key)]["precision"] = dict(
                    common=census.info, sample_hits=sampled_inside,
                    exact=census.exact[name], residual=residual[name].summary(),
                    baseline=raw.summary(), baseline_rrmse_batch_cv=_batch_cv(raw_ratios))
    result = {}
    for name, estimate in estimates.items():
        z = estimate.theta[:, 1:]
        truth = graph.truth[:, 1:]
        aligned = z @ alignment(z, truth)
        orders = diagnostics[name]
        by_order = {k: sqrt(v["numerator"]["total"] / v["denominator"]["total"])
                    for k, v in orders.items()}
        pooled = sum(v["numerator"]["total"] for v in orders.values())
        normalizer = sum(v["denominator"]["total"] for v in orders.values())
        result[name] = dict(rrmse=sqrt(pooled / normalizer), evaluation_by_order=orders,
                            rrmse_by_order=by_order,
                            rrmse9=by_order.get("9"),
                            position_rmse=(None if graph.target == HYPERBOLIC else
                                           float(np.linalg.norm(aligned - truth) / sqrt(len(z)))),
                            alpha_rmse=float(np.sqrt(np.mean((estimate.theta[:, 0] - graph.truth[:, 0])**2))))
    return result


def evaluate(graph, estimates, seed, count=1_000_000, *, precision=False):
    """All methods and all optimizer checkpoints traverse one common sample."""
    if not estimates:
        return {}
    if precision:
        if set(estimates) not in ({"scale", "cine"}, {"scale", "cine_refit"}, {"scale", "cine_refit_cm"}, {"scale", "seed"}):
            raise ValueError("Precision evaluation needs both paired C fits")
        return _evaluate_points(graph, estimates, seed, count, precision=True)
    points = {}
    for name, estimate in estimates.items():
        checkpoints = getattr(estimate, "stability", None)
        if checkpoints:
            points.update({id(point): point for point in checkpoints.values()})
        else:
            points[id(estimate)] = estimate
    metrics = _evaluate_points(graph, points, seed, count)
    result = {}
    for name, estimate in estimates.items():
        checkpoints = getattr(estimate, "stability", None)
        if checkpoints:
            path = {str(cap): dict(point.optimizer, **metrics[id(point)])
                    for cap, point in checkpoints.items()}
            result[name] = dict(metrics[id(checkpoints[min(checkpoints)])], stability=path)
        else:
            result[name] = metrics[id(estimate)]
    return result


def select_coverage_targets(graph, seed, count=1_000_000):
    """Select targets using probabilities and independent candidates before responses."""
    n = len(graph.truth)
    expected_degree = np.zeros(n)
    candidate_targets = {}
    for m in graph.expected:
        for edges, w in candidate_evaluation(graph, m, seed, count, balanced=False):
            p = graph.predict(m, edges) * w
            for column in edges.T:
                expected_degree += np.bincount(column, p, minlength=n)
        uniform = UniformEdges(n, m).draw(rng_for(seed, 32, m), count)
        probabilities = graph.predict(m, uniform)
        sorted_indices = np.argsort(probabilities)
        i = np.round((count - 1) * np.linspace(.05, .999, 10)).astype(int)
        candidate_targets[m] = uniform[sorted_indices[i]]
    indices = np.argsort(expected_degree)
    nodes = indices[(n * (np.arange(10) + .5) / 10).astype(int)]
    return nodes, candidate_targets


def coverage(graph, estimate, covariance, nodes, candidate_targets):
    """All intervals use the original J_i inverse, with no singular-block fallback."""
    if graph.target != INNER or estimate.target != INNER:
        raise ValueError("CV uses the inner-product model")
    z = estimate.theta[:, 1:]
    q = alignment(z, graph.truth[:, 1:])
    transform = np.eye(estimate.theta.shape[1])
    transform[1:, 1:] = q.T
    if covariance.shape != (*estimate.theta.shape, estimate.theta.shape[1]):
        raise ValueError("Expected one square covariance block per vertex")
    valid = np.isfinite(covariance).all(axis=(1, 2))
    valid[valid] = np.isclose(covariance[valid], covariance[valid].transpose(0, 2, 1),
                              rtol=1e-8, atol=1e-12).all(axis=(1, 2))
    valid[valid] = np.linalg.eigvalsh(covariance[valid])[:, 0] > 0
    covariance = np.where(valid[:, None, None], covariance, np.nan)
    rotated_covariance = transform @ covariance @ transform.T
    centered = np.column_stack((estimate.theta[:, 0], z @ q))
    variance = np.diagonal(rotated_covariance[nodes], axis1=1, axis2=2)
    half = 1.96 * np.sqrt(np.where(variance > 0, variance, np.nan))
    error = abs(centered[nodes] - graph.truth[nodes])
    ok = np.isfinite(half) & np.isfinite(error)
    covered = np.where(ok, (error <= half).astype(float), np.nan)
    outcome = {"vertices": nodes.tolist(),
               "theta_covered": covered, "theta_length": np.where(ok, 2 * half, np.nan), "edges": {},
               "information_issues": estimate.information_issues or {},
               "invalid_covariance_vertices": np.flatnonzero(~valid).tolist(),
               "invalid_theta_indices": np.argwhere(~ok).tolist()}
    for m, edges in candidate_targets.items():
        z_members = z[edges]
        derivative = np.concatenate((np.ones((*edges.shape, 1)),
                                     interaction_scale(m, z.shape[1])
                                     * (z_members.sum(axis=1, keepdims=True) - z_members)), axis=2)
        variance = np.einsum("emd,emdf,emf->e", derivative, covariance[edges], derivative)
        half = 1.96 * np.sqrt(np.where(variance > 0, variance, np.nan))
        eta = estimate.beta[m] + scores(estimate.theta, edges, INNER)
        truth_eta = graph.beta[m] + scores(graph.truth, edges, INNER)
        # Monotonicity permits the coverage test on eta. The factored sigmoid
        # difference avoids cancellation even when both endpoints round to 1.
        with np.errstate(invalid="ignore"):
            width = np.exp(log_expit(eta + half) + log_expit(half - eta)) * -np.expm1(-2 * half)
        ok = (np.isfinite(half) & np.isfinite(eta) & np.isfinite(truth_eta)
              & np.isfinite(width) & (width > 0))
        inside = np.where(ok, (abs(eta - truth_eta) <= half).astype(float), np.nan)
        outcome["edges"][m] = dict(members=edges, covered=inside, length=np.where(ok, width, np.nan),
                                   invalid_indices=np.flatnonzero(~ok).tolist(),
                                   invalid_member_information=np.flatnonzero(~valid[edges].all(axis=1)).tolist())
    return outcome
